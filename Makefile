CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -pedantic -DNDEBUG
LDLIBS ?= -lm -pthread
.PHONY: all clean test
all: CODIX
CODIX: src/CODIX.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
	@{ $(CC) --version; printf "%s\n" "CC=$(CC)" "CFLAGS=$(CFLAGS)" "LDLIBS=$(LDLIBS)"; sha256sum $<; } > build-info.txt
test: CODIX
	python3 tests/smoke.py
clean:
	rm -f CODIX build-info.txt
