#[test]
fn audit19_d01_d02_d03_d05_ds41_partial_truncate_wraparound_video_and_retryable_snapshot() {
    use crate::realtime_session::Ds41RealtimeSession;
    use std::sync::Arc;
    use tensvode_core_error::RealtimeErrorCode;
    use tensvode_engine_core::realtime::CancellationToken;
    use tensvode_engine_core::{RealtimeDecodeOptions, RealtimeModelSession, StreamInputChunk};

    let gen_script = find_synthetic_generator();
    let hf_dir = temp_dir("audit19_d01_d02_d03_d05");
    let status = Command::new(find_python3())
        .arg(&gen_script)
        .arg("--out")
        .arg(&hf_dir)
        .arg("--seed")
        .arg("4199")
        .status()
        .expect("failed launching generate_synthetic_ds41.py");
    assert!(status.success(), "synthetic DS4.1 generator failed");

    let engine = Arc::new(Ds41RealEngine::open_hf_dir(&hf_dir).unwrap());
    let win = engine.config().sliding_window;
    assert_eq!(win, 128, "expected synthetic DS41 sliding_window == 128");

    // D03: VideoEmbeddings must NOT silently expand placeholder tokens!
    let mut sess_vid = Ds41RealtimeSession::new(Arc::clone(&engine));
    assert!(
        !sess_vid.capabilities().supports_video_in,
        "D03: DS41 must not advertise unsupported video_in"
    );
    let vid_err = sess_vid
        .append_input_chunk(
            StreamInputChunk::VideoEmbeddings {
                frame_seq: 0,
                is_keyframe: true,
                n_tokens: 4,
                token_embeddings: vec![1.0_f32; 64],
                grid_thw: [1, 2, 2],
                pts_us: 0,
            },
            512,
        )
        .unwrap_err();
    assert_eq!(
        vid_err.realtime_code(),
        Some(RealtimeErrorCode::UnsupportedModality),
        "D03: VideoEmbeddings must fail closed with UnsupportedModality"
    );

    // D01 + D05: Partial truncate matches cold forward AND invalid truncate before anchor does NOT consume snapshot!
    let prompt = vec![0_u32, 4, 17, 42, 77, 103, 5, 7];
    let p_len = prompt.len();
    let mut sess = Ds41RealtimeSession::new(Arc::clone(&engine));
    sess.append_input_chunk(StreamInputChunk::TextTokens(prompt.clone()), 512)
        .unwrap();
    let cancel = CancellationToken::new();
    let mut gen4 = Vec::new();
    sess.decode_until_eot(
        &RealtimeDecodeOptions {
            max_new_tokens: 4,
            temperature: 0.0,
            ..RealtimeDecodeOptions::default()
        },
        &cancel,
        &mut |ev| {
            gen4.push(ev.token_id);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(gen4.len(), 4);

    // D05: Request invalid target (p_len - 1 = 7 < snap_pos 8) -> MUST error AND preserve snapshot!
    let bad_err = sess.interrupt_and_truncate(p_len - 1).unwrap_err();
    assert_eq!(
        bad_err.realtime_code(),
        Some(RealtimeErrorCode::StateCheckpointMissing)
    );
    // Retry valid partial truncate (keep 2 of 4 generated tokens -> pos = p_len + 2)!
    let tr = sess.interrupt_and_truncate(p_len + 2).unwrap();
    assert_eq!(tr.new_token_pos, p_len + 2);
    assert_eq!(tr.replayed_tokens, 1);

    // Cold reference session with exact same `prompt + gen4[..2]` tokens:
    let mut cold = Ds41RealtimeSession::new(Arc::clone(&engine));
    let mut expected_prefix = prompt.clone();
    expected_prefix.extend_from_slice(&gen4[..2]);
    cold.append_input_chunk(StreamInputChunk::TextTokens(expected_prefix), 512)
        .unwrap();
    let max_d01_diff = sess
        .last_logits()
        .iter()
        .zip(cold.last_logits().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_d01_diff < 1e-4,
        "D01: partial truncate logits must match cold forward, max_diff={max_d01_diff}"
    );

    // D02: Wrap-around KV rollback past W=128 (prefill 124, decode 10 -> 134, keep 130, append 23)
    // AND full 2*W wrap-around directly on Ds41SessionState!
    let mut sess_wrap = Ds41RealtimeSession::new(Arc::clone(&engine));
    let p_wrap: Vec<u32> = (0..(win - 4)).map(|i| 3 + (i as u32 % 200)).collect();
    sess_wrap
        .append_input_chunk(StreamInputChunk::TextTokens(p_wrap.clone()), 512)
        .unwrap();
    let mut gen_wrap = Vec::new();
    sess_wrap
        .decode_until_eot(
            &RealtimeDecodeOptions {
                max_new_tokens: 10, // crosses sliding_window=128: 124 -> 134!
                temperature: 0.0,
                ..RealtimeDecodeOptions::default()
            },
            &cancel,
            &mut |ev| {
                gen_wrap.push(ev.token_id);
                Ok(())
            },
        )
        .unwrap();
    assert!(
        gen_wrap.len() >= 8,
        "expected >= 8 tokens crossing W=128, got {}",
        gen_wrap.len()
    );
    let keep_gen = gen_wrap.len() - 3; // >= 5 -> total >= 129 > W=128!
    let keep_pos = p_wrap.len() + keep_gen;
    sess_wrap.interrupt_and_truncate(keep_pos).unwrap();
    sess_wrap
        .append_input_chunk(StreamInputChunk::TextTokens(vec![23]), 512)
        .unwrap();

    let mut cold_wrap = Ds41RealtimeSession::new(Arc::clone(&engine));
    let mut wrap_prefix = p_wrap;
    wrap_prefix.extend_from_slice(&gen_wrap[..keep_gen]);
    wrap_prefix.push(23);
    cold_wrap
        .append_input_chunk(StreamInputChunk::TextTokens(wrap_prefix), 512)
        .unwrap();
    let max_d02_diff = sess_wrap
        .last_logits()
        .iter()
        .zip(cold_wrap.last_logits().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_d02_diff < 1e-4,
        "D02: sliding-window wrap-around rollback + append must match cold forward, max_diff={max_d02_diff}"
    );

    // D02 (exact audit counterexample): generate 131 steps inside a single turn starting at pos=0,
    // keep 129 (> W=128), then append token 23 -> MUST match cold forward of 129 + [23] bit-for-bit!
    let mut st_wrap = engine.new_session();
    let cfg = engine.config();
    let toks131: Vec<u32> = (0..(win + 3)).map(|i| 3 + ((i * 7) as u32 % 200)).collect();
    let mut rb = st_wrap.begin_turn_rollback(0, toks131.len(), cfg);
    for (pos, &tok) in toks131.iter().enumerate() {
        let pre = st_wrap.capture_window_slots(pos, 1, cfg);
        let _ = engine
            .forward_batch_logits_with_hiddens(&[tok], pos, &mut st_wrap, false)
            .unwrap();
        st_wrap.record_turn_window_undo(&mut rb, pre, 1);
        st_wrap.record_turn_single_step(&mut rb);
    }
    st_wrap.rollback_turn(rb, win + 1, cfg); // keep 129 of 131!
    let (l_after_rb, _) = engine
        .forward_batch_logits_with_hiddens(&[23], win + 1, &mut st_wrap, false)
        .unwrap();

    let mut st_cold = engine.new_session();
    let mut cold_seq = toks131[..win + 1].to_vec();
    cold_seq.push(23);
    let (l_cold, _) = engine
        .forward_batch_logits_with_hiddens(&cold_seq, 0, &mut st_cold, false)
        .unwrap();
    let max_d02_exact = l_after_rb[0]
        .iter()
        .zip(l_cold.last().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_d02_exact < 1e-4,
        "D02 (131->129+23 wrap-around): max_diff={max_d02_exact}"
    );

    let _ = fs::remove_dir_all(&hf_dir);
}
