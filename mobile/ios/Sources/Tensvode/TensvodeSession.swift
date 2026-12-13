import Foundation
import TensvodeFFI

public enum TensvodeError: Error, LocalizedError {
    case abiMismatch(Int32)
    case probeFailed(Int32)
    case openFailed(Int32)
    case generationFailed(Int32)
    case sessionClosed

    public var errorDescription: String? {
        switch self {
        case .abiMismatch(let code): return "Tensvode ABI version mismatch (code=\(code))"
        case .probeFailed(let code): return "Tensvode model probe failed (code=\(code))"
        case .openFailed(let code): return "Tensvode session open failed (code=\(code))"
        case .generationFailed(let code): return "Tensvode generation failed (code=\(code))"
        case .sessionClosed: return "Tensvode session is already closed"
        }
    }
}

public struct TensvodeProbeSummary: Sendable {
    public let shardCount: UInt32
    public let layerCount: UInt32
    public let expertCount: UInt32
    public let expertUsedCount: UInt32
    public let estimatedFixedBytes: UInt64
    public let estimatedStreamedBytes: UInt64
    public let singleExpertBytes: UInt64
    public let canRun: Bool
}

public struct TensvodeSessionStats: Sendable {
    public let logicalReads: UInt64
    public let physicalReads: UInt64
    public let cacheHits: UInt64
    public let cacheMisses: UInt64
    public let peakPoolBytes: UInt64
    public let reclaimedBytes: UInt64
}

/// Thread-safe Swift wrapper around the versioned `tensvode_ffi.h` (`TV_SESSION_ABI_VERSION = 1`)
/// 64-bit generational mobile session handle, with iOS memory-warning allocator reclaim.
public final class TensvodeSession: @unchecked Sendable {
    private var handle: TvHandle = 0
    private let lock = NSLock()

    public static func probeModel(
        at path: String,
        requestedBackend: UInt32 = 0,
        memoryBudgetBytes: UInt64
    ) throws -> TensvodeProbeSummary {
        var info = TvModelProbeInfo()
        let rc = path.withCString { cPath in
            tv_model_probe(cPath, requestedBackend, memoryBudgetBytes, &info)
        }
        guard rc == 0 else {
            throw TensvodeError.probeFailed(rc)
        }
        return TensvodeProbeSummary(
            shardCount: info.shard_count,
            layerCount: info.layer_count,
            expertCount: info.expert_count,
            expertUsedCount: info.expert_used_count,
            estimatedFixedBytes: info.estimated_fixed_resident_bytes,
            estimatedStreamedBytes: info.estimated_streamed_expert_bytes,
            singleExpertBytes: info.single_expert_bytes,
            canRun: info.can_run != 0
        )
    }

    public init(
        modelPath: String,
        memoryBudgetBytes: UInt64 = 0,
        expertPoolSlots: UInt32 = 32,
        expertPoolBytes: UInt64 = 128 * 1024 * 1024,
        lookaheadMode: UInt32 = 2
    ) throws {
        var cfg = TvSessionConfig()
        cfg.abi_version = UInt32(TV_SESSION_ABI_VERSION)
        cfg.requested_backend = 0
        cfg.memory_budget_bytes = memoryBudgetBytes
        cfg.expert_pool_max_slots = expertPoolSlots
        cfg.expert_pool_max_bytes = expertPoolBytes
        cfg.lookahead_mode = lookaheadMode
        var outHandle: TvHandle = 0
        let rc = modelPath.withCString { cPath in
            tv_session_open(cPath, &cfg, &outHandle)
        }
        guard rc == 0 else {
            throw TensvodeError.openFailed(rc)
        }
        self.handle = outHandle
    }

    deinit {
        close()
    }

    public func close() {
        lock.lock()
        defer { lock.unlock() }
        if handle != 0 {
            _ = tv_engine_destroy(handle)
            handle = 0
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
    public func notifyMemoryPressure(targetFreeBytes: UInt64 = .max) -> UInt64 {
        lock.lock()
        let h = handle
        lock.unlock()
        guard h != 0 else { return 0 }
        var reclaimed: UInt64 = 0
        _ = tv_session_notify_memory_pressure(h, targetFreeBytes, &reclaimed)
        return reclaimed
    }

    public func metrics() -> TensvodeSessionStats? {
        lock.lock()
        let h = handle
        lock.unlock()
        guard h != 0 else { return nil }
        var m = TvSessionMetrics()
        guard tv_session_get_metrics(h, &m) == 0 else { return nil }
        return TensvodeSessionStats(
            logicalReads: m.logical_reads,
            physicalReads: m.physical_reads,
            cacheHits: m.cache_hits,
            cacheMisses: m.cache_misses,
            peakPoolBytes: m.peak_pool_bytes,
            reclaimedBytes: m.reclaimed_bytes
        )
    }
}
