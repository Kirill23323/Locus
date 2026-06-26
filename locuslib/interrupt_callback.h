#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>

class InterruptCallback {
public:
  virtual ~InterruptCallback() = default;

  virtual void operator()() = 0;

  static void Set(InterruptCallback *cb);
  static InterruptCallback *Get();
  static void Check();
  static size_t GetPeriodHint(size_t work_per_iter);

private:
  static thread_local InterruptCallback *instance;
};

class InterruptScope {
public:
  explicit InterruptScope(InterruptCallback *cb);
  ~InterruptScope();

private:
  InterruptCallback *prev;
};