# MS per-expert widths ("expert groups"): GGUF format, version 1

Status: stable (2026-11-26). Any later change gets a dated note at the top of this file.

- 2026-11-26: engine notes added at the end of "Engine behaviour". The file format is unchanged.

## Idea

A 3-D MoE expert tensor of one layer (`ffn_gate_exps`, `ffn_up_exps` or `ffn_down_exps`) may store its experts in up to
6 **groups**. Each group is an ordinary 3-D MS tensor of ONE MS type (MS_C1..MS_C6), holding a subset of the experts.
The expert -> group assignment is free per expert and independent per tensor kind and per layer: gate, up and down of
the same layer may use different assignments. The router (`ffn_gate_inp`) and expert ids are NOT permuted.

The result of the layer is exactly that of an ungrouped tensor whose expert `e` is the matrix stored for `e` in its group.

## Layout

For one grouped tensor kind `K` of layer `N` (K = `ffn_gate_exps`, `ffn_up_exps` or `ffn_down_exps`), with
`n_expert` experts (hparam `<arch>.expert_count`, 256 for Qwen3.6-35B-A3B) and G groups (2 <= G <= 6):

| item | name | content |
|---|---|---|
| group 0 | `blk.N.K.weight` | shape `[ne0, ne1, n_0]`, type MS_C<k0> (ids 201..206) |
| group g (1 <= g < G) | `blk.N.K.<g>.weight`, e.g. `blk.N.ffn_up_exps.1.weight` | shape `[ne0, ne1, n_g]`, type MS_C<kg> |
| expert map (metadata) | key `msffn.expert_groups.blk.N.K.weight` | array of `n_expert` integers: the group of each expert, `0 <= group < G` |
| format version (metadata) | key `msffn.expert_groups` | UINT32 = 1, present once in every file that has at least one expert map |

- `ne0`, `ne1` are the shape of one expert, the same as in the ungrouped tensor (gate/up `[2048, 512]`,
  down `[512, 2048]` for the 35B). All groups of a kind have the same `ne0`, `ne1`.
- Group `g` holds the experts `e` with `map[e] == g` **in ascending order of `e`**: the expert at index `i` of group `g`
  (along `ne[2]`) is the `i`-th smallest expert id with `map[e] == g`. So `n_g = count(map == g)`, every group
  `0..G-1` has at least one expert, and `sum(n_g) == n_expert`.
- The expert map array type: UINT8 recommended; INT8, UINT16, INT16, UINT32, INT32 are also accepted.
- Group types are any of MS_C1..MS_C6 (the block layout is unchanged: 512 weights per block, 4 + 64k bytes). Two groups
  may have the same type (legal, only useful for tests). Bytes of group g: `n_g * ne1 * (ne0/512) * (4 + 64*k_g)`.
- A tensor kind without an expert map is written exactly as today: one tensor `blk.N.K.weight` of shape
  `[ne0, ne1, n_expert]` and no `msffn.expert_groups.*` key for it. Grouped and ungrouped kinds can be mixed freely in
  a file, also within a layer.
- G = 1 (a map of all zeros) is accepted and is the same as no map; writers should not emit it.
- Tensor order in the file is free (GGUF is by name); writing the groups of a kind next to each other is recommended.
- `general.file_type` stays 200 (MOSTLY_MS). All other `msffn.*` keys are unchanged.
- NextN/MTP layers follow the same rules if they have expert tensors.
- Not in version 1: grouped `ffn_gate_up_exps` (merged gate+up), grouped `*_shexp` (shared expert, 2-D), non-MS group types.

## Hadamard rotation

The input rotation of a grouped kind is the rotation of its base name: `prism.hadamard.weight_names` (and the per-weight
block size / sign id arrays) list `blk.N.K.weight` exactly as for an ungrouped file, and the rotation applies to every
group of K. The group names `blk.N.K.<g>.weight` (g >= 1) must NOT appear in any `prism.hadamard.*` list. All groups of a
kind must therefore be encoded with the same rotation (same block size, same sign vector).

## Example (35B, layer 3, up projection split 128 experts MS_C4 / 128 experts MS_C3)

```
msffn.expert_groups                          = 1                      (UINT32)
msffn.expert_groups.blk.3.ffn_up_exps.weight = [1,0,0,1,...]          (UINT8 x 256)
blk.3.ffn_up_exps.weight    MS_C4  [2048, 512, 128]   experts with map==0, ascending
blk.3.ffn_up_exps.1.weight  MS_C3  [2048, 512, 128]   experts with map==1, ascending
blk.3.ffn_gate_exps.weight  MS_C4  [2048, 512, 256]   (ungrouped, no key)
```

## Engine behaviour (ms-llama.cpp, branch ms-frac-widths)

- Loads the groups, checks every rule above (shapes, counts, types, version, Hadamard names) and fails with an error
  naming the tensor otherwise. One graph node per kind (a MUL_MAT_ID over all groups): no extra router work, each selected
  expert is read once, in its own width (CPU and CUDA).
- Older engines cannot load these files: they stop at load with
  `tensor 'blk.N.K.weight' has wrong shape; expected ..., n_expert, got ..., n_0` (group 0 has fewer experts).
- Engine notes (implementation, not format):
  - CUDA runs one launch per group (MMVQ for up to 8 tokens, the MS tensor core kernel above); a launch computes only the
    slots whose expert is in its group. The fused gate+up(+GLU, +shared expert) mat-vec is used only when gate and up of a
    layer have the same map and the same type in each group; otherwise gate and up run as two MUL_MAT_IDs and a GLU (as for
    ungrouped gate and up of different types).
  - Maps with the same content share one I32 tensor per buffer type; tensor overrides (`-ot`, `--n-cpu-moe`) match a group
    by its base name `blk.N.K.weight`, so all groups of a kind go to one buffer type.
  - Not supported with expert groups: the MoE cache (grouped layers are left out of it) and split mode `tensor` (load error).
