// Forwards routine registration to Rust, which keeps the linker from
// dropping the static library.

void R_init_epistat_extendr(void *dll);

void R_init_epistat(void *dll) {
    R_init_epistat_extendr(dll);
}
