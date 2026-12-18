"""Predict Benchmark 2 kcat with the frozen seed-3407 DEKP hybrid model."""

import json
import pickle
import random
import sys

from common import ASSETS, MODELS


def dekp(work, inputs):
    import joblib
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import T5Tokenizer

    base = MODELS / "07_DEKP/experiments"
    source = base / "code"
    sys.path.insert(0, str(source))
    from Encode.extract_pdb_feature import get_graph_fea
    from pretrain_reproduce import KcatDataset, MetaDecoder, graph_collate_fn
    from tokenizer import MolTranBertTokenizer

    run = base / "kcat/runs/seed3407_bs256"
    config_file = run / "config.json"
    cfg = json.loads(config_file.read_text())
    if cfg.get("seed") != 3407 or cfg.get("feature_dim_list") != [1024, 1024]:
        raise ValueError("Unexpected DEKP configuration")
    keys = ("seq_vocab_size", "smi_vocab_size", "feature_dim_list", "hidden", "num_layers",
            "protein_len", "smi_len", "dropout", "kernel_size")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, tree = run / "best.pt", run / "ET_latent.joblib"
    model = MetaDecoder(**{key: cfg[key] for key in keys}).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model.eval()
    regressor = joblib.load(tree)
    if (regressor.n_features_in_, regressor.n_estimators, regressor.random_state) != (160, 100, 3407):
        raise ValueError("Unexpected DEKP ExtraTrees model")
    protein = T5Tokenizer.from_pretrained(str(source / "prot_t5_xl_uniref50"),
                                          do_lower_case=False, local_files_only=True)
    ligand = MolTranBertTokenizer(str(source / "bert_vocab.txt"))
    if len(protein) != cfg["seq_vocab_size"] or len(ligand) != cfg["smi_vocab_size"]:
        raise ValueError("Unexpected DEKP tokenizer vocabulary")

    audit = json.loads((work / "input_audit.json").read_text())
    features = ASSETS / "dekp" / audit["dataset"]
    if (work / "features").is_dir():
        features = work / "features"
    protein_path, ligand_path = features / "t5_by_sequence.pkl", features / "trfm_by_smiles.pkl"
    with protein_path.open("rb") as stream:
        proteins = pickle.load(stream)
    with ligand_path.open("rb") as stream:
        ligands = pickle.load(stream)

    graphs, values, errors, ready = {}, {}, {}, []
    for key, row in inputs.items():
        seq, smi, path = row["sequence"], row["substrate_smiles"], row["pdbpath"]
        if len(seq) + 1 > cfg["protein_len"] or len(smi) + 2 > cfg["smi_len"]:
            errors[key] = "EXCEEDS_TRAINING_TOKEN_LENGTH"
            continue
        if seq not in proteins or smi not in ligands:
            errors[key] = "MISSING_EXACT_EMBEDDING"
            continue
        try:
            if path not in graphs:
                graph = get_graph_fea(path)
                if (graph.x.ndim != 2 or graph.x.shape[0] == 0 or graph.x.shape[1] != 42
                        or graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != 92
                        or not torch.isfinite(graph.x).all() or not torch.isfinite(graph.edge_attr).all()):
                    raise ValueError("INVALID_GRAPH")
                graphs[path] = graph
        except (ValueError, KeyError, IndexError) as exc:
            errors[key] = str(exc)
            continue
        ready.append(row)

    class PredictionDataset(KcatDataset):
        def __init__(self, rows):
            self.seq_tokenzier, self.smi_tokenzier = protein, ligand
            self.seq_vocab_size, self.smi_vocab_size = len(protein), len(ligand)
            self.max_prolen, self.max_smi_len = cfg["protein_len"], cfg["smi_len"]
            self.seq = [row["sequence"] for row in rows]
            self.smi = [row["substrate_smiles"] for row in rows]
            self.identifiers = [row["prediction_key"] for row in rows]
            self.sequences = self.seq.copy()
            self.y, self.ec_numbers, self.types = [0.] * len(rows), [""] * len(rows), [""] * len(rows)
            self.graphlist = [graphs[row["pdbpath"]] for row in rows]
            self.concat_fea = []
            for seq, smi in zip(self.seq, self.smi):
                pair = [np.asarray(ligands[smi]).reshape(-1), np.asarray(proteins[seq]).reshape(-1)]
                if any(vector.shape != (1024,) or not np.isfinite(vector).all() for vector in pair):
                    raise ValueError("Invalid DEKP embedding")
                self.concat_fea.append(np.concatenate(pair).astype(np.float32))

    random.seed(3407)
    np.random.seed(3407)
    torch.manual_seed(3407)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(3407)
    loader = DataLoader(PredictionDataset(ready), batch_size=256, shuffle=False,
                        collate_fn=graph_collate_fn)
    with torch.no_grad():
        for graph, seq, smi, features, _, identifiers, *_ in loader:
            model(graph.to(device), seq.to(device), smi.to(device), features.to(device))
            latent = model.encode().detach().cpu().numpy()
            if latent.shape != (len(identifiers), 160) or not np.isfinite(latent).all():
                raise ValueError("Invalid DEKP latent features")
            values.update(zip(identifiers, regressor.predict(latent)))
    return values, errors, [checkpoint, tree, config_file, protein_path, ligand_path,
                            ASSETS / "dekp/structures.csv", source / "pretrain_reproduce.py",
                            source / "Encode/extract_pdb_feature.py"]
