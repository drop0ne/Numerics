CC ?= cc
CXX ?= c++
CFLAGS ?= -O2
CXXFLAGS ?= -O2
PYTHON ?= python3
WARN = -Wall -Wextra -Wpedantic -Wconversion -Werror -ffp-contract=off -UNDEBUG
SAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie
PROGRAMS = build/check-c build/check-cpp

.PHONY: all test bench sanitize clean
all: $(PROGRAMS)
build:
	mkdir -p build
build/check-c: c/numerics.h tests/check.c tests/driver.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 tests/check.c $(LDFLAGS) -lm -o $@
build/check-cpp: cpp/numerics.hpp tests/check.cpp tests/driver.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 tests/check.cpp $(LDFLAGS) -o $@
test: all
	$(PYTHON) tests/check.py
bench: all
	$(PYTHON) tests/check.py --bench
sanitize:
	$(MAKE) clean
	$(MAKE) CFLAGS="$(SAN)" CXXFLAGS="$(SAN)" test
	$(MAKE) clean
clean:
	$(RM) $(PROGRAMS)
