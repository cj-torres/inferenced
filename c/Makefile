CC ?= cc
CFLAGS ?= -O2 -g
CFLAGS += -std=c11 -Wall -Wextra -Werror -Wno-misleading-indentation -fPIC -fstack-protector-strong -D_FORTIFY_SOURCE=2
LDLIBS += -lpthread -lm
all: libsystem_inference.so example
libsystem_inference.so: system_inference.c system_inference.h
	$(CC) $(CFLAGS) -shared -Wl,-z,relro,-z,now -Wl,-soname,libsystem_inference.so.1 -o $@ system_inference.c $(LDLIBS)
example: ../examples/embed.c libsystem_inference.so
	$(CC) $(CFLAGS) -I. -o $@ ../examples/embed.c -L. -lsystem_inference -Wl,-rpath,'$$ORIGIN' $(LDLIBS)
	ln -sf libsystem_inference.so libsystem_inference.so.1
clean:
	rm -f libsystem_inference.so libsystem_inference.so.1 example
.PHONY: all clean
