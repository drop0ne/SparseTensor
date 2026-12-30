CC ?= cc
CXX ?= c++
PYTHON ?= python3
CFLAGS ?= -O2
CXXFLAGS ?= -O2
WARN = -Wall -Wextra -Wpedantic -Wconversion -Werror
BINS = build/sparse-c build/sparse-cpp
APIS = build/test-c build/test-cpp
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: all test clean bench
all: $(BINS)

build:
	mkdir -p $@

build/sparse-c: c/main.c c/sparse.c c/sparse.h cli/frames.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 c/sparse.c c/main.c $(LDFLAGS) -o $@

build/sparse-cpp: cpp/main.cpp cpp/sparse.hpp cli/frames.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 cpp/main.cpp $(LDFLAGS) -o $@

build/test-c: tests/test.c c/sparse.c c/sparse.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 c/sparse.c tests/test.c $(LDFLAGS) -o $@

build/test-cpp: tests/test.cpp cpp/sparse.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 tests/test.cpp $(LDFLAGS) -o $@

test: all $(APIS)
	./build/test-c
	./build/test-cpp
	$(PYTHON) tests/test.py

bench: all
	$(PYTHON) tests/bench.py

clean:
	$(RM) $(BINS) $(APIS)
