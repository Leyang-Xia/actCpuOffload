# Upstream Vendor Record: FiniteStateEntropy (FSE)

- **Repository**: https://github.com/Cyan4973/FiniteStateEntropy
- **Commit**: `9f30e0918f87bd835fa040d922a208d7b219e50b` (v0.9.0, 2024-03-10 Asia/Shanghai)
- **License**: BSD-2-Clause (dual-licensed BSD-2-Clause / GPLv2; BSD-2-Clause selected; see `LICENSE`)
- **Scope**: Minimal 13 files from `lib/` (`fse_compress.c`, `fse_decompress.c`, `entropy_common.c`, `hist.c`, and required headers) plus root `LICENSE`, `UPSTREAM.md`, and local symbol-isolation header `fse_symbols.h`.
- **Modifications to upstream files**: None (verbatim copies). All 37 exported global symbols are prefixed with `act_` at compile time via `-include fse_symbols.h`.

## Vendored File SHA-256 Checksums

```
c676df0814357087a875943355095d0eaf24e28c4ef6c0523a2c2c1b23712f66  LICENSE
55d5afad22479eb914a82c2b3fc083bb294ba852be4eaa4bb7eb2d85608c1d04  fse_compress.c
f4e554538d61e67647212ad9ad329b8235e75c2868e6e0f6917b9bfb54184979  fse_decompress.c
6e99c67fa85d9f4d992b0fa12d0c0f6cd03e76efafe310792f65e19bcfbf0681  entropy_common.c
689c63d7c103293e6cf640a08c7e7b9ea877b5954e26ffe329f6430e4911ae69  hist.c
eb01351af5e4b84dbbe43c7f656bae928011dd7ce2f9c1c67b694d23d29e74a5  fse.h
fac32e240134107e88e12a39b7627322c12eaf0cd841b3eb22f4e4e06a271a3e  hist.h
0477e8f4a997df95cada7690c415b6d6b0b1a5465dc856f4f9a87d9a026bbd75  huf.h
10920d6fa1285886bba72e321f0d2d6b91a6f873a007025e137b6467160850af  bitstream.h
7f66c2e88dd54c925a3f0442ea46e93e7a7f0e795495ce2f91ae4c544db70756  mem.h
561c025528b07ea326bd5263f37c9b20b20fd46090dd229cc317dd7ec8e12ee1  compiler.h
edb9d6ae7b0b544e17be942f62515884c60c29bf9dcd0f6d635ab70212d519d1  debug.h
e02849631bb58873c1a02ec5ff09cfac9132ed1fb439291fad75e728eec1c0a7  error_private.h
92a58fcbcf6efb32322eb6ed2f2d3b14d5a1334d7b788d84d336c2e188832c95  error_public.h
```
