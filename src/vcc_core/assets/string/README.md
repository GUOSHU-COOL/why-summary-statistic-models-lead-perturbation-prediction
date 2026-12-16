# STRING network edges

`string_edges_perts_ge400.tsv` is the exact undirected gene-pair table used by the original model: STRING v12, perturbation vocabulary, combined score at least 400, columns `g1`, `g2`, `score`. The score is on the 0–1000 scale and is divided by 1000 when the model constructs similarity. No edge is filled with zero.

The cached table had SHA-256 `c55154cfd99daed49ad9326bb09e558f9c15c7658a1a214522ecd6f2fb5761c1`. Data credit: STRING database. See `THIRD_PARTY_NOTICES.md` at repository root.
