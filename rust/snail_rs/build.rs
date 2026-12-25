fn main() {
    let dir = "vendor/scipy_zvode";
    let mut b = cc::Build::new();
    b.file(format!("{dir}/zvode.c")).file(format!("{dir}/shim.c")).include(dir).warnings(false);
    // SciPy builds its C with meson c_std=c17 (ISO mode). Keep the same floating-point
    // contraction behaviour as that build: GCC in ISO mode does not fuse a*b+c into FMA;
    // clang's default (fp-contract=on) is what SciPy's clang-built wheels use.
    let compiler = b.get_compiler();
    if compiler.is_like_gnu() && !compiler.is_like_clang() {
        b.flag("-std=c17");
    } else {
        b.flag_if_supported("-std=c17");
    }
    b.compile("scipy_zvode");
    println!("cargo:rerun-if-changed={dir}");
}
