package org.sylvode.tensvode

import java.util.concurrent.atomic.AtomicLong

/**
 * Idiomatic Kotlin wrapper binding directly to `tensvode-engine-android` JNI exports,
 * including real Android `ComponentCallbacks2.onTrimMemory` -> `ExpertPool` byte reclamation.
 */
class TensvodeSession private constructor(initialHandle: Long) : AutoCloseable {
    private val handle = AtomicLong(initialHandle)

    companion object {
        init {
            System.loadLibrary("tensvode_engine_android")
        }

        @JvmStatic
        external fun nativeProbeModel(
            modelPath: String,
            requestedBackend: Int,
            memoryBudgetBytes: Long
        ): String

        @JvmStatic
        external fun nativeSessionOpen(
            modelPath: String,
            memoryBudgetBytes: Long,
            expertPoolSlots: Int,
            expertPoolBytes: Long,
            lookaheadMode: Int
        ): Long

        @JvmStatic
        external fun nativeSessionCancel(handle: Long): Int

        @JvmStatic
        external fun nativeOnTrimMemory(handle: Long, trimLevel: Int, targetFreeBytes: Long): Long

        @JvmStatic
        external fun nativeGetMetrics(handle: Long): String

        @JvmStatic
        external fun nativeSessionClose(handle: Long): Int

        fun probeModel(
            modelPath: String,
            requestedBackend: Int = 0,
            memoryBudgetBytes: Long
        ): String = nativeProbeModel(modelPath, requestedBackend, memoryBudgetBytes)

        fun open(
            modelPath: String,
            memoryBudgetBytes: Long = 0L,
            expertPoolSlots: Int = 32,
            expertPoolBytes: Long = 128L * 1024L * 1024L,
            lookaheadMode: Int = 2
        ): TensvodeSession {
            val h = nativeSessionOpen(
                modelPath,
                memoryBudgetBytes,
                expertPoolSlots,
                expertPoolBytes,
                lookaheadMode
            )
            require(h != 0L) { "Failed to open Tensvode mobile session for $modelPath" }
            return TensvodeSession(h)
        }
    }

    /** Cancels only the active turn while keeping the resident session reusable. */
    fun cancelCurrentTurn(): Boolean {
        val h = handle.get()
        return h != 0L && nativeSessionCancel(h) == 0
    }

    /** Forwards Android `onTrimMemory(level)` directly to `ExpertPool::shrink_under_pressure`. */
    fun onTrimMemory(trimLevel: Int, targetFreeBytes: Long = Long.MAX_VALUE): Long {
        val h = handle.get()
        if (h == 0L) return 0L
        return nativeOnTrimMemory(h, trimLevel, targetFreeBytes)
    }

    fun getMetricsJson(): String {
        val h = handle.get()
        if (h == 0L) return "{}"
        return nativeGetMetrics(h)
    }

    override fun close() {
        val h = handle.getAndSet(0L)
        if (h != 0L) {
            nativeSessionClose(h)
        }
    }
}
