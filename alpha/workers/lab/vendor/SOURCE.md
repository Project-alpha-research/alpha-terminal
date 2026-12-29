# Where these files come from

Copied byte for byte from the public repository `ZhuoHan1998/FactorBench-Release` on GitHub, commit
`936595160bd75a2924aebcb792d96624d88e1ce8`. Its `alphagen` and `gplearn` folders are those of
`RL-MLDM/alphagen` at commit `259687e8f316994426416c530a94842a2fe6405e`, by its own notes.

- Used by `hunt_formulas.py`: the formula language (`alphagen`, `alphagen_generic`, `alphagen_qlib`)
  and the genetic search (`gplearn`).
- Used by `hunt_features.py`: `methods/alpha101/alpha101.py`.
- Only to read: `methods/gp/run.py`, the driver whose limits and first depth we took, and
  `methods/alphagen/data.py`.

Do not edit or format them. To change one, take the whole file of a newer commit and write its hash
here; `alpha/tests/test_hunt_formulas.py` compares them.

The first column is the place here, the second the path there, the third the SHA-256 of the file.

| Here | There | SHA-256 |
|---|---|---|
| alphagen/data/expression.py | factor_mining/vendor/alphagen/alphagen/data/expression.py | 1944290d4c80efcc8b52f2b887f2b84fe8ef6825ea04c241bc587ba387bfc34a |
| alphagen/data/calculator.py | factor_mining/vendor/alphagen/alphagen/data/calculator.py | 0bfc65db2935c8ba8e1a49603a1c92445d0d900fe1adcd976d991471bd770ebf |
| alphagen/data/parser.py | factor_mining/vendor/alphagen/alphagen/data/parser.py | a528d025f0ef51a360b0d8ed4fe3894c4a260330b7669ca5ad1d6c3a0016ee7e |
| alphagen/utils/__init__.py | factor_mining/vendor/alphagen/alphagen/utils/__init__.py | 593555926cf7724f69a7143288b76030179dd0fe7d3645efc19be87c47ff2d79 |
| alphagen/utils/correlation.py | factor_mining/vendor/alphagen/alphagen/utils/correlation.py | fd4052198cacef7c719f4095ed5d33af9df8a3267b3b6cad81d4d351eee721a9 |
| alphagen/utils/logging.py | factor_mining/vendor/alphagen/alphagen/utils/logging.py | af40aa759dd63c633f556bcc02a99c3eae8fa5db56dad582ca2a8f150b5fc723 |
| alphagen/utils/maybe.py | factor_mining/vendor/alphagen/alphagen/utils/maybe.py | a9a389c65641d86e64986b5cd6f580e29273f3b1e7942afa4b3414ec75fa965a |
| alphagen/utils/misc.py | factor_mining/vendor/alphagen/alphagen/utils/misc.py | 9ec66218e43e178447818000a0c8d0a9b9187173893d50303ac47297c6c9ae66 |
| alphagen/utils/pytorch_utils.py | factor_mining/vendor/alphagen/alphagen/utils/pytorch_utils.py | 350d29958e496b7b30905791f784761b4bf2b52805d4e3657706cc877d401d5f |
| alphagen/utils/random.py | factor_mining/vendor/alphagen/alphagen/utils/random.py | 0e079bbcfc67e61758e231cce9c35492e72b92a307d7baf39739a455b4070154 |
| alphagen_generic/operators.py | factor_mining/vendor/alphagen/alphagen_generic/operators.py | 0b7664fa0662dfcd67fa7645120e7a9b0cb1ef0b79368622b97bf7ba09dd1eeb |
| alphagen_generic/features.py | factor_mining/vendor/alphagen/alphagen_generic/features.py | 7db95af1691ea36dd04468572b746005140175ee4c03d55936fd6d946758748e |
| alphagen_qlib/calculator.py | factor_mining/vendor/alphagen/alphagen_qlib/calculator.py | 8e5cf1f841e04a55d12dcd02176198a3f274155d44b4946990c3c3a8a89a6cbb |
| alphagen_qlib/stock_data.py | factor_mining/vendor/alphagen/alphagen_qlib/stock_data.py | 9faa1bc3b2466d9f243bd4562f219ec103ebbda5c4a25639b2aaf1cbd1b62db5 |
| gplearn/__init__.py | factor_mining/vendor/alphagen/gplearn/__init__.py | 5fa4c75b0348f4c1d6176b077d607c1c985c16c0cc3bb66015cd6d601b2b328c |
| gplearn/_program.py | factor_mining/vendor/alphagen/gplearn/_program.py | 26eb1aa8a706b796ca0d0e354e06b54a8a24fc945e9ab664f50fd74d9423d001 |
| gplearn/fitness.py | factor_mining/vendor/alphagen/gplearn/fitness.py | 5a8079a0d4f16ed550ebea9b79c82f58dd141ab2d00d47e7719074b57556a0b0 |
| gplearn/functions.py | factor_mining/vendor/alphagen/gplearn/functions.py | 04d2c1e09ff433d4e784576605feba102c22b2dcfb214faaf09ccfa70ea678f0 |
| gplearn/genetic.py | factor_mining/vendor/alphagen/gplearn/genetic.py | fa6231531a1c22e70dfbe3335b0744e0b46b13f8b9865d32a22fff70227b3fa8 |
| gplearn/utils.py | factor_mining/vendor/alphagen/gplearn/utils.py | 503500bde95a54f79e24f79942782f2f050b9c6cf08fac2761111676bfce14ba |
| methods/alphagen/data.py | factor_mining/methods/alphagen/data.py | acd8764d21dfe1eafcdbc9d4a884dd85ab19f710738e2078bbf1462957a2541c |
| methods/gp/run.py | factor_mining/methods/gp/run.py | 9bd512aa2f602c6214dbac7836695aea9afe610646cc8ce6e365fd39d12a5477 |
| methods/alpha101/alpha101.py | factor_mining/methods/alpha101/alpha101.py | 4f12cdd217bf1ff0e6feac1935f4bf5d16c131577d938f9b897205e559209009 |
