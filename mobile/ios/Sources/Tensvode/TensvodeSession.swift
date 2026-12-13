import Foundation
import TensvodeFFI

public enum TensvodeError: Error, LocalizedError {
    case abiMismatch(Int32, String)
    case probeFailed(Int32, String)
    case openFailed(Int32, String)
    case generationFailed(Int32, String)
    case sessionClosed

    public var errorDescription: String? {
        switch self {
        case .abiMismatch(let code, let detail):
            return "Tensvode ABI version mismatch (code=\(code)): \(detail)"
        case .probeFailed(let code, let detail):
            return "Tensvode model probe failed (code=\(code)): \(detail)"
        case .openFailed(let code, let detail):
            return "Tensvode session open failed (code=\(code)): \(detail)"
        case .generationFailed(let code, let detail):
            return "Tensvode generation failed (code=\(code)): \(detail)"
        case .sessionClosed:
            return "Tensvode session is already closed"
        }
    }
}

public enum TensvodeMemoryPressure: UInt32, Sendable {
    case normal = 0
    case moderate = 1
    case low = 2
    case critical = 3
}

public struct TensvodeProbeSummary: Sendable {
    public let modelFamily: UInt32
    public let shardCount: UInt32
    public let vocabSize: UInt32
    public let layerCount: UInt32
    public let hiddenDim: UInt32
    public let expertCount: UInt32
    public let expertUsedCount: UInt32
    public let recommendedMode: UInt32
    public let effectiveBackend: UInt32
    public let totalTensorBytes: UInt64
    public let fixedResidentBytes: UInt64
    public let streamedExpertBytes: UInt64
    public let singleExpertBytes: UInt64
    public let canRunInBudget: Bool
}

public struct TensvodeSessionStats: Sendable {
    public let modelFamily: UInt32
    public let effectiveBackend: UInt32
    public let residentBytes: UInt64
    public let streamedBytes: UInt64
    public let logicalReads: UInt64
    public let physicalReads: UInt64
    public let cacheHits: UInt64
    public let cacheMisses: UInt64
    public let peakPoolBytes: UInt64
    public let reclaimBytesFreed: UInt64
}

private final class StreamCallbackBox {
    let onToken: (String) -> Void

    init(_ onToken: @escaping (String) -> Void) {
        self.onToken = onToken
    }
}

private func tensvodeSwiftTokenTrampoline(
    utf8Ptr: UnsafePointer<UInt8>?,
    len: Int,
    userdata: UnsafeMutableRawPointer?
) {
    guard let ptr = utf8Ptr, len > 0, let raw = userdata else {
        return
    }
    let box = Unmanaged<StreamCallbackBox>.fromOpaque(raw).takeUnretainedValue()
    let data = Data(bytes: ptr, count: len)
    let text = String(decoding: data, as: UTF8.self)
    box.onToken(text)
}

/// Thread-safe Swift wrapper around the versioned `tensvode_ffi.h` (`TV_SESSION_ABI_VERSION = 1`)
/// 64-bit generational mobile session handle, with streaming generation and iOS memory-warning reclaim.
public final class TensvodeSession: @unchecked Sendable {
    private var handle: TvHandle = 0
    private let lock = NSLock()

    public static func lastErrorMessage() -> String {
        var buffer = [CChar](repeating: 0, count: 512)
        let written = tv_last_error_message(&buffer, buffer.count)
        guard written > 0 else { return "" }
        return String(cString: buffer)
    }

    public static func globalShutdownJoin() -> Int32 {
        tv_global_shutdown_join()
    }

    public static func probeModel(
        at path: String,
        requestedBackend: UInt32 = UInt32(TV_BACKEND_AUTO),
        memoryBudgetBytes: UInt64
    ) throws -> TensvodeProbeSummary {
        var info = TvModelProbeInfo()
        let rc = path.withCString { cPath in
            tv_model_probe(cPath, requestedBackend, memoryBudgetBytes, &info)
        }
        guard rc == TV_OK else {
            throw TensvodeError.probeFailed(rc, Self.lastErrorMessage())
        }
        return TensvodeProbeSummary(
            modelFamily: info.model_family,
            shardCount: info.shard_count,
            vocabSize: info.vocab_size,
            layerCount: info.layer_count,
            hiddenDim: info.hidden_dim,
            expertCount: info.expert_count,
            expertUsedCount: info.expert_used_count,
            recommendedMode: info.recommended_mode,
            effectiveBackend: info.effective_backend,
            totalTensorBytes: info.total_tensor_bytes,
            fixedResidentBytes: info.fixed_resident_bytes,
            streamedExpertBytes: info.streamed_expert_bytes,
            singleExpertBytes: info.single_expert_bytes,
            canRunInBudget: info.can_run_in_budget != 0
        )
    }

    public init(
        modelPath: String,
        memoryBudgetBytes: UInt64 = 0,
        expertPoolSlots: UInt32 = 0,
        expertPoolBytes: UInt64 = 0,
        lookaheadMode: UInt32 = UInt32(TV_LES_MODE_OFF),
        requestedBackend: UInt32 = UInt32(TV_BACKEND_AUTO),
        memoryMode: UInt32 = UInt32(TV_MEMORY_MODE_AUTO),
        maxContextTokens: UInt32 = 2048
    ) throws {
        var cfg = TvSessionConfig()
        cfg.abi_version = UInt32(TV_SESSION_ABI_VERSION)
        cfg.memory_mode = memoryMode
        cfg.requested_backend = requestedBackend
        cfg.lookahead_mode = lookaheadMode
        cfg.enable_draft = 0
        cfg.max_context_tokens = maxContextTokens
        cfg.app_budget_bytes = memoryBudgetBytes
        cfg.expert_pool_slots = expertPoolSlots
        cfg.expert_pool_bytes = expertPoolBytes
        var outHandle: TvHandle = 0
        let rc = modelPath.withCString { cPath in
            tv_session_open(cPath, &cfg, &outHandle)
        }
        guard rc == TV_OK else {
            let detail = Self.lastErrorMessage()
            if rc == TV_ERR_UNSUPPORTED_ABI {
                throw TensvodeError.abiMismatch(rc, detail)
            }
            throw TensvodeError.openFailed(rc, detail)
        }
        self.handle = outHandle
    }

    deinit {
        close()
    }

    public func close() {
        lock.lock()
        let h = handle
        handle = 0
        lock.unlock()
        if h != 0 {
            _ = tv_handle_close(h)
            _ = tv_handle_drain(h)
        }
    }

    /// Streams UTF-8 token deltas synchronously into `onToken` until completion or `cancelCurrentTurn()`.
    public func generateStream(
        prompt: String,
        maxNewTokens: Int = 256,
        onToken: @escaping (String) -> Void
    ) throws {
        lock.lock()
        let h = handle
        lock.unlock()
        guard h != 0 else {
            throw TensvodeError.sessionClosed
        }
        let box = StreamCallbackBox(onToken)
        let opaque = Unmanaged.passUnretained(box).toOpaque()
        let rc: Int32 = withExtendedLifetime(box) {
            prompt.withCString { cPrompt in
                tv_session_generate_stream(
                    h,
                    cPrompt,
                    max(1, maxNewTokens),
                    tensvodeSwiftTokenTrampoline,
                    opaque
                )
            }
        }
        guard rc == TV_OK else {
            throw TensvodeError.generationFailed(rc, Self.lastErrorMessage())
        }
    }

    /// Cancels only the currently executing generation turn while keeping the session reusable.
    public func cancelCurrentTurn() {
        lock.lock()
        let h = handle
        lock.unlock()
        if h != 0 {
            _ = tv_session_cancel(h)
        }
    }

    /// Forwards iOS `didReceiveMemoryWarning` directly to Tensvode's live `ExpertPool` reclaim path.
    @discardableResult
    public func notifyMemoryPressure(
        _ pressure: TensvodeMemoryPressure = .critical
    ) -> UInt64 {
        lock.lock()
        let h = handle
        lock.unlock()
        guard h != 0 else { return 0 }
        var reclaimed: UInt64 = 0
        _ = tv_session_notify_memory_pressure(h, pressure.rawValue, &reclaimed)
        return reclaimed
    }

    public func metrics() -> TensvodeSessionStats? {
        lock.lock()
        let h = handle
        lock.unlock()
        guard h != 0 else { return nil }
        var m = TvSessionMetrics()
        guard tv_session_get_metrics(h, &m) == TV_OK else { return nil }
        return TensvodeSessionStats(
            modelFamily: m.model_family,
            effectiveBackend: m.effective_backend,
            residentBytes: m.resident_bytes,
            streamedBytes: m.streamed_bytes,
            logicalReads: m.logical_reads,
            physicalReads: m.physical_reads,
            cacheHits: m.cache_hits,
            cacheMisses: m.cache_misses,
            peakPoolBytes: m.peak_pool_bytes,
            reclaimBytesFreed: m.reclaim_bytes_freed
        )
    }
}
