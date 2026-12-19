/** An API failure. `retryable` marks the ones worth trying again (rate limits, 5xx, network). */
export class ProviderError extends Error {
  constructor(
    message: string,
    readonly status: number | undefined,
    readonly retryable: boolean,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "ProviderError";
  }
}

/**
 * The caller cancelled before the request was sent. Nothing reached the provider, so the spend
 * guard settles the attempt at $0 and a quota takes it back off its count (wasNotDispatched).
 * Named AbortError, so it's still classified as a cancellation; the caller's reason is its cause.
 */
export class NotDispatchedAbortError extends Error {
  readonly dispatched = false;
  readonly retryable = false;
  constructor(signal: AbortSignal, message = "Cancelled before the request was sent") {
    super(message, { cause: signal.reason });
    this.name = "AbortError";
  }
}

/** The error to throw when the caller cancelled: the caller's own reason, or an AbortError. */
export function cancellationError(signal: AbortSignal): Error {
  return signal.reason instanceof Error
    ? signal.reason
    : new DOMException("The request was cancelled", "AbortError");
}

/**
 * The provider accepted the call, but its response couldn't be read, so what the call cost is
 * unknown. Not retried; callers whose reservations are estimates stop their budgets on it.
 */
export class ProviderResponseError extends ProviderError {
  readonly costUnknown = true;
  constructor(message: string, options?: ErrorOptions) {
    super(message, undefined, false, options);
    this.name = "ProviderResponseError";
  }
}

/** No answer within our deadline. Not retried: the slow attempt may already be billed. */
export class ProviderTimeoutError extends ProviderError {
  constructor(message: string, options?: ErrorOptions) {
    super(message, undefined, false, options);
    this.name = "ProviderTimeoutError";
  }
}
