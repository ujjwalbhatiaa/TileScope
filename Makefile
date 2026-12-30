CXX ?= c++
FLAGS = -std=c++17 -pthread -Wall -Wextra -Wpedantic
CXXFLAGS ?= -O3
.PHONY: all test sanitize report clean
all: check bench
check: tests.cpp attention.hpp
	$(CXX) $(FLAGS) $(CXXFLAGS) tests.cpp -o check
bench: benchmark.cpp attention.hpp
	$(CXX) $(FLAGS) $(CXXFLAGS) benchmark.cpp -o bench
test: check
	./check
sanitize:
	$(CXX) $(FLAGS) -O1 -fno-omit-frame-pointer -fsanitize=address,undefined tests.cpp -o checked
	./checked
report: test bench
	./bench > results.csv.tmp && mv results.csv.tmp results.csv
	./bench full > full.csv.tmp && mv full.csv.tmp full.csv
	./bench local > local.csv.tmp && mv local.csv.tmp local.csv
	python3 report.py
clean:
	rm -f check checked bench results.csv.tmp
