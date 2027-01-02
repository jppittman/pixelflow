# Link a Rust binary with the WASI reactor CRT. _initialize runs constructors.
# Rust exports its ordinary entry function as __main_void on this target.
target=wasm32-wasip1-threads
libdir=$("${RUSTC:-rustc}" --target "$target" --print target-libdir)
crt="$libdir/self-contained"
if [[ ! -f "$crt/crt1-reactor.o" ]]; then
    echo "Missing WASI reactor startup object in $crt" >&2
    exit 1
fi
reactor_flags=(
    -C link-self-contained=no
    -L "native=$crt"
    -C "link-arg=$crt/crt1-reactor.o"
    -C link-arg=--entry=_initialize
    -C link-arg=--export=__stack_pointer
)
