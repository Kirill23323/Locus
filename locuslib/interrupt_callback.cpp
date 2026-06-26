#include "locuslib/interrupt_callback.h"

// InterruptCallback: static member definition

thread_local InterruptCallback *InterruptCallback::instance = nullptr;

// InterruptCallback: static method implementations

void InterruptCallback::Set(InterruptCallback *cb) { instance = cb; }

InterruptCallback *InterruptCallback::Get() { return instance; }

void InterruptCallback::Check() {
  if (instance) {
    (*instance)();
  }
}

size_t InterruptCallback::GetPeriodHint(size_t work_per_iter) {
  constexpr size_t TARGET = 10000;

  if (work_per_iter == 0) {
    return 1;
  }

  size_t period = TARGET / work_per_iter;

  if (period < 1) {
    return 1;
  }
  if (period > 100000) {
    return 100000;
  }

  return period;
}

// InterruptScope: implementations

InterruptScope::InterruptScope(InterruptCallback *cb) {
  prev = InterruptCallback::Get();
  InterruptCallback::Set(cb);
}

InterruptScope::~InterruptScope() { InterruptCallback::Set(prev); }
