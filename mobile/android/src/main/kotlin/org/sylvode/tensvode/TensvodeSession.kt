package org.sylvode.tensvode

import java.util.concurrent.atomic.AtomicLong

/**
 * Idiomatic Kotlin wrapper binding 1-to-1 to `tensvode-engine-android` JNI exports
 * (`Java_org_sylvode_tensvode_TensvodeSession_*`), including streaming generation,
 * turn cancellation, and `ComponentCallbacks2.onTrimMemory` -> `ExpertPool` reclamation.
 */
class TensvodeSession private constructor(initialHandle: Long) : AutoCloseable {
    fun interface TokenListener {
        fun onToken(delta: String)
    }

    private val handle = AtomicLong(initialHandle)

    companion object {
        const val BACKEND_AUTO: Int = 0
        const val BACKEND_CPU: Int = 1
        const val BACKEND_METAL: Int = 2
        const val BACKEND_VULKAN: Int = 3

        const val MEMORY_MODE_AUTO: Int = 0
        const val MEMORY_MODE_FULL_RESIDENT: Int = 1
        const val MEMORY_MODE_STREAMING_EXPERTS: Int = 2

        const val LES_MODE_OFF: Int = 0
        const val LES_MODE_SHADOW_OBSERVE: Int = 1
        const val LES_MODE_ACTIVE_ONE_LAYER: Int = 2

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
            lookaheadMode: Int,
            requestedBackend: Int,
            memoryMode: Int,
            maxContextTokens: Int
        ): Long

        @JvmStatic
        external fun nativeSessionGenerateStream(
            handle: Long,
            prompt: String,
            maxNewTokens: Int,
            listener: TokenListener
        ): Int

        @JvmStatic
        external fun nativeSessionCancel(handle: Long): Int

        @JvmStatic
        external fun nativeOnTrimMemory(handle: Long, trimLevel: Int): Long

        @JvmStatic
        external fun nativeGetMetrics(handle: Long): String

        @JvmStatic
        external fun nativeSessionClose(handle: Long): Int

        @JvmStatic
        external fun nativeGlobalShutdownJoin(): Int

        @JvmStatic
        external fun nativeLastErrorMessage(): String

        fun probeModel(
            modelPath: String,
            requestedBackend: Int = BACKEND_AUTO,
            memoryBudgetBytes: Long
        ): String = nativeProbeModel(modelPath, requestedBackend, memoryBudgetBytes)

        fun open(
            modelPath: String,
            memoryBudgetBytes: Long = 0L,
            expertPoolSlots: Int = 0,
            expertPoolBytes: Long = 0L,
            lookaheadMode: Int = LES_MODE_OFF,
            requestedBackend: Int = BACKEND_AUTO,
            memoryMode: Int = MEMORY_MODE_AUTO,
            maxContextTokens: Int = 2048
        ): TensvodeSession {
            val h = nativeSessionOpen(
                modelPath,
                memoryBudgetBytes,
                expertPoolSlots,
                expertPoolBytes,
                lookaheadMode,
                requestedBackend,
                memoryMode,
                maxContextTokens
            )
            require(h != 0L) {
                val detail = nativeLastErrorMessage()
                if (detail.isNotEmpty()) {
                    "Failed to open Tensvode mobile session for $modelPath: $detail"
                } else {
                    "Failed to open Tensvode mobile session for $modelPath"
                }
            }
            return TensvodeSession(h)
        }

        /** Joins global background FFI workers before unloading the native shared library. */
        fun globalShutdownJoin(): Int = nativeGlobalShutdownJoin()
    }

    /** Streams UTF-8 token deltas into [listener] until completion or [cancelCurrentTurn]. */
    fun generateStream(
        prompt: String,
        maxNewTokens: Int = 256,
        listener: TokenListener
    ): Int {
        val h = handle.get()
        if (h == 0L) return -1
        return nativeSessionGenerateStream(h, prompt, maxNewTokens.coerceAtLeast(1), listener)
    }

    /** Cancels only the active turn while keeping the resident session reusable. */
    fun cancelCurrentTurn(): Boolean {
        val h = handle.get()
        return h != 0L && nativeSessionCancel(h) == 0
    }

    /** Forwards Android `ComponentCallbacks2.onTrimMemory(level)` to `ExpertPool` reclamation. */
    fun onTrimMemory(trimLevel: Int): Long {
        val h = handle.get()
        if (h == 0L) return 0L
        return nativeOnTrimMemory(h, trimLevel)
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
