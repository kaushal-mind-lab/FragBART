# Main-comparison scoring

FragBART, SAFE-GPT, and SELF-BART use temperature 1.0, top-p 1.0, top-k 50,
total length 202, and batch size 256. The same windows also score top-p 0.95
and top-k 0. AAE, GenMol, MolGPT,
SMILES-LSTM, and VAE keep their documented native samplers. The reported
FragBART checkpoint is `(p_full, mask_fraction) = (0.60, 0.75)`.

Each model and generation seed 42–46 writes one ordered stream of at least
20,000 raw attempts. Generation does not filter or refill. SAFE attachment
repair builds an unsanitized graph, selects the first largest component by
heavy-atom count, removes dummy atoms, and then validates that component.
SMILES and SELFIES select a component before sanitization. Identities are
RDKit canonical SMILES without stereochemistry.

## Cascade window

The cascade window is the first 10,000 attempts.

- Validity = valid molecules / 10,000, with duplicates retained.
- Uniqueness = unique valid identities / valid molecules.
- Novelty = unique valid identities absent from TRAIN / unique valid identities.
- Yield = novel count per 10,000 attempts.
- Seed recovery = unique valid identities present in TRAIN.
- Genuine yield = novel molecules whose maximum Morgan Tanimoto to TRAIN is
  strictly below 0.7. Radius 2, 2048 bits, full TRAIN, no subsampling.
- Molecular and scaffold internal diversity use every valid cascade observation,
  with duplicates retained. Empty scaffolds stay in the population:
  empty–empty distance 0, empty–nonempty distance 1, otherwise
  1 − Morgan Tanimoto.

For every model and seed:

`yield + seed recovery + duplicate valid outputs + invalid attempts = 10000`.

## Distribution window

The distribution window is the first 10,000 valid molecules from the same
ordered stream. Duplicates stay in the window and there is no novelty filter.
FCD uses the fixed 10,000-molecule TEST draw (seed 42). KL uses the fixed
10,000-molecule TRAIN draw (seed 42) and keeps generated duplicates. A stream
with fewer than 10,000 valid molecules is extended. The windows are not
shortened.

The validation sweep uses the same windows and the validation FCD reference.
It selects the corruption setting before the test comparison.
