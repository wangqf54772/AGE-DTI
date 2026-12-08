from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import torch

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA)}
ESM_ALLOWED_AA = set("ACDEFGHIKLMNPQRSTVWYBXZUO")


def _safe_cache_load(cache_path: Path):
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")
    return None


def _save_tensor_cache(cache_path: Path, tensor: torch.Tensor, meta: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": tensor.cpu(), "meta": meta}, cache_path)


def _hash_to_int(text: str, modulo: int) -> int:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(h, 16) % modulo


def _hashed_smiles_features(smiles: str, n_bits: int = 1024) -> np.ndarray:
    """Fallback molecular fingerprint when RDKit is not installed.

    This is not chemically ideal, but it keeps the training pipeline runnable.
    For paper experiments, install RDKit and use Morgan/MACCS features.
    """
    x = np.zeros(n_bits, dtype=np.float32)
    s = str(smiles)
    for n in [1, 2, 3, 4]:
        for i in range(max(0, len(s) - n + 1)):
            idx = _hash_to_int(s[i : i + n], n_bits)
            x[idx] += 1.0
    if x.sum() > 0:
        x = x / np.sqrt((x * x).sum())
    return x


def _rdkit_features(smiles: str, n_bits: int = 1024) -> np.ndarray | None:
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        return None

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.zeros(n_bits + 167 + 10, dtype=np.float32)

    morgan = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    morgan_arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(morgan, morgan_arr)

    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros((167,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)

    desc = np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            mol.GetNumHeavyAtoms(),
            rdMolDescriptors.CalcFractionCSP3(mol),
            Descriptors.NumValenceElectrons(mol),
        ],
        dtype=np.float32,
    )
    return np.concatenate([morgan_arr, maccs_arr, desc], axis=0).astype(np.float32)


def _standardize_last_columns(x: np.ndarray, n_desc: int = 10) -> np.ndarray:
    if x.shape[1] < n_desc:
        return x
    out = x.copy()
    desc = out[:, -n_desc:]
    mean = np.nanmean(desc, axis=0, keepdims=True)
    std = np.nanstd(desc, axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    desc = (desc - mean) / std
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    out[:, -n_desc:] = desc
    return out


def build_drug_features(
    smiles_list: Iterable[str],
    cache_path: str | Path | None = None,
    n_bits: int = 1024,
    force_rebuild: bool = False,
) -> torch.Tensor:
    cache_path = Path(cache_path) if cache_path else None
    if cache_path and not force_rebuild:
        cached = _safe_cache_load(cache_path)
        if cached is not None:
            return cached["x"].float()

    feats: List[np.ndarray] = []
    rdkit_available = _rdkit_features("CC", n_bits=n_bits) is not None
    for smi in smiles_list:
        if rdkit_available:
            f = _rdkit_features(smi, n_bits=n_bits)
            assert f is not None
        else:
            f = _hashed_smiles_features(smi, n_bits=n_bits)
        feats.append(f)
    x = np.stack(feats, axis=0).astype(np.float32)
    if rdkit_available:
        x = _standardize_last_columns(x, n_desc=10)
    tensor = torch.from_numpy(x).float()
    if cache_path:
        _save_tensor_cache(
            cache_path,
            tensor,
            {"kind": "drug", "rdkit": rdkit_available, "n_bits": n_bits, "dim": tensor.shape[1]},
        )
    return tensor


def _protein_composition(seq: str) -> np.ndarray:
    seq = str(seq).upper()
    x = np.zeros(len(AA), dtype=np.float32)
    valid = 0
    for ch in seq:
        if ch in AA_TO_IDX:
            x[AA_TO_IDX[ch]] += 1.0
            valid += 1
    if valid > 0:
        x /= valid
    return x


def _protein_dipeptide(seq: str) -> np.ndarray:
    seq = str(seq).upper()
    x = np.zeros(len(AA) * len(AA), dtype=np.float32)
    valid = 0
    for a, b in zip(seq[:-1], seq[1:]):
        if a in AA_TO_IDX and b in AA_TO_IDX:
            x[AA_TO_IDX[a] * len(AA) + AA_TO_IDX[b]] += 1.0
            valid += 1
    if valid > 0:
        x /= valid
    return x


def _protein_hashed_kmer(seq: str, n_bits: int = 512, ks: Tuple[int, ...] = (3,)) -> np.ndarray:
    seq = str(seq).upper()
    x = np.zeros(n_bits, dtype=np.float32)
    for k in ks:
        for i in range(max(0, len(seq) - k + 1)):
            kmer = seq[i : i + k]
            if all(ch in AA_TO_IDX for ch in kmer):
                x[_hash_to_int(kmer, n_bits)] += 1.0
    if x.sum() > 0:
        x = x / np.sqrt((x * x).sum())
    return x


def _protein_length_features(seq: str) -> np.ndarray:
    length = max(1, len(str(seq)))
    return np.array(
        [
            np.log1p(length),
            min(length, 2048) / 2048.0,
            1.0 if length > 1024 else 0.0,
        ],
        dtype=np.float32,
    )


def _build_handcrafted_target_features(sequence_list: Iterable[str], kmer_bits: int = 512) -> torch.Tensor:
    feats: List[np.ndarray] = []
    for seq in sequence_list:
        feats.append(
            np.concatenate(
                [
                    _protein_composition(seq),
                    _protein_dipeptide(seq),
                    _protein_hashed_kmer(seq, n_bits=kmer_bits, ks=(3,)),
                    _protein_length_features(seq),
                ],
                axis=0,
            )
        )
    x = np.stack(feats, axis=0).astype(np.float32)
    return torch.from_numpy(x).float()


def _resolve_esm_model_path(model_path: str | Path) -> Path:
    """Resolve an ESM-2 checkpoint path robustly for Windows/script execution.

    The user usually runs commands from the project root DTI-1.0.  If not, we
    also try the project root inferred from this file:
    DTI-1.0/agedti/data/features.py -> parents[2] == DTI-1.0.
    """
    p = Path(model_path).expanduser()
    candidates = [p]
    if not p.is_absolute():
        candidates.append(Path.cwd() / p)
        candidates.append(Path(__file__).resolve().parents[2] / p)
    for c in candidates:
        if c.exists():
            return c.resolve()
    tried = "\n".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Cannot find ESM-2 checkpoint. Please put esm2_t12_35M_UR50D.pt in the project root "
        "or pass --esm2_model_path /path/to/esm2_t12_35M_UR50D.pt. Tried:\n" + tried
    )


def _clean_sequence_for_esm(seq: str, max_len: int) -> str:
    seq = str(seq).upper().replace(" ", "").replace("\n", "").replace("\r", "")
    if not seq:
        seq = "X"
    seq = "".join(ch if ch in ESM_ALLOWED_AA else "X" for ch in seq)
    if max_len and max_len > 0:
        seq = seq[:max_len]
    return seq if seq else "X"


def build_esm2_target_features(
    sequence_list: Iterable[str],
    model_path: str | Path,
    repr_layer: int = 12,
    batch_size: int = 8,
    device: str = "auto",
    max_len: int = 1022,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute mean-pooled ESM-2 protein representations.

    This function is intended for offline feature caching.  It loads the local
    ESM-2 checkpoint, runs inference without gradients, pools residue features
    by mean pooling, and returns a CPU tensor of shape [num_targets, esm_dim].

    For esm2_t12_35M_UR50D.pt, repr_layer=12 and the output dim is 480.
    Sequences longer than max_len are truncated by default to avoid positional
    embedding length errors on ESM-2 checkpoints.
    """
    try:
        import esm
    except Exception as exc:
        raise ImportError(
            "The 'esm' package is required for ESM-2 features. Install it with: pip install fair-esm"
        ) from exc

    ckpt = _resolve_esm_model_path(model_path)
    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    print(f"[ESM2] loading checkpoint: {ckpt}")
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(ckpt))
    model.eval()
    model = model.to(torch_device)
    batch_converter = alphabet.get_batch_converter()

    raw_sequences = list(sequence_list)
    cleaned_sequences = [_clean_sequence_for_esm(seq, max_len=max_len) for seq in raw_sequences]
    truncated = sum(len(str(seq)) > len(cleaned) for seq, cleaned in zip(raw_sequences, cleaned_sequences))
    if truncated > 0:
        print(f"[ESM2] truncated {truncated}/{len(cleaned_sequences)} sequences to max_len={max_len}")

    outputs: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(cleaned_sequences), batch_size):
            batch_seqs = cleaned_sequences[start : start + batch_size]
            batch_data = [(str(start + i), seq) for i, seq in enumerate(batch_seqs)]
            _, _, batch_tokens = batch_converter(batch_data)
            batch_tokens = batch_tokens.to(torch_device)

            result = model(batch_tokens, repr_layers=[repr_layer], return_contacts=False)
            token_reps = result["representations"][repr_layer]

            pooled = []
            for i, seq in enumerate(batch_seqs):
                seq_len = len(seq)
                rep = token_reps[i, 1 : seq_len + 1].mean(dim=0)
                pooled.append(rep.detach().cpu())
            outputs.append(torch.stack(pooled, dim=0))

            done = min(start + batch_size, len(cleaned_sequences))
            print(f"[ESM2] encoded {done}/{len(cleaned_sequences)} targets", end="\r")
    print()

    x = torch.cat(outputs, dim=0).float()
    if normalize:
        x = torch.nn.functional.normalize(x, p=2, dim=-1)
    return x


def build_target_features(
    sequence_list: Iterable[str],
    cache_path: str | Path | None = None,
    kmer_bits: int = 512,
    force_rebuild: bool = False,
    target_feature_type: str = "handcrafted",
    esm_model_path: str | Path | None = None,
    esm_repr_layer: int = 12,
    esm_batch_size: int = 8,
    esm_device: str = "auto",
    esm_max_len: int = 1022,
    esm_normalize: bool = True,
) -> torch.Tensor:
    """Build target protein features.

    target_feature_type:
        handcrafted: AAC + dipeptide + hashed 3-mer + length features, dim = 935
        esm2:        mean-pooled ESM-2 features, dim = 480 for esm2_t12_35M
        concat:      handcrafted + ESM-2, dim = 935 + 480 = 1415 for defaults

    ESM-2 features are computed once and cached to cache_path.  Later training
    runs load the cached tensor directly and do not reload the ESM-2 model.
    """
    target_feature_type = str(target_feature_type).lower()
    if target_feature_type not in {"handcrafted", "esm2", "concat"}:
        raise ValueError("target_feature_type must be one of: handcrafted, esm2, concat")

    cache_path = Path(cache_path) if cache_path else None
    if cache_path and not force_rebuild:
        cached = _safe_cache_load(cache_path)
        if cached is not None:
            return cached["x"].float()

    sequence_list = list(sequence_list)
    parts: List[torch.Tensor] = []
    meta = {
        "kind": "target",
        "target_feature_type": target_feature_type,
        "kmer_bits": kmer_bits,
    }

    if target_feature_type in {"handcrafted", "concat"}:
        handcrafted = _build_handcrafted_target_features(sequence_list, kmer_bits=kmer_bits)
        parts.append(handcrafted)
        meta["handcrafted_dim"] = int(handcrafted.shape[1])

    if target_feature_type in {"esm2", "concat"}:
        if esm_model_path is None:
            raise ValueError("esm_model_path is required when target_feature_type is 'esm2' or 'concat'.")
        esm_x = build_esm2_target_features(
            sequence_list=sequence_list,
            model_path=esm_model_path,
            repr_layer=int(esm_repr_layer),
            batch_size=int(esm_batch_size),
            device=str(esm_device),
            max_len=int(esm_max_len),
            normalize=bool(esm_normalize),
        )
        parts.append(esm_x)
        meta.update(
            {
                "esm_dim": int(esm_x.shape[1]),
                "esm_model_path": str(esm_model_path),
                "esm_repr_layer": int(esm_repr_layer),
                "esm_batch_size": int(esm_batch_size),
                "esm_max_len": int(esm_max_len),
                "esm_normalize": bool(esm_normalize),
            }
        )

    tensor = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    tensor = tensor.float()
    meta["dim"] = int(tensor.shape[1])
    if cache_path:
        _save_tensor_cache(cache_path, tensor, meta)
    return tensor
