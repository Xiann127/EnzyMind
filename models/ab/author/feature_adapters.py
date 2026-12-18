"""Adapters that combine published model components with local features."""

import json
import pickle
import re
from itertools import islice
from pathlib import Path

from .io import file_hash, write_csv


def batches(items, size):
    it = iter(items)
    while batch := list(islice(it, size)):
        yield batch


def unikp(inputs, assets, work, config):
    import sys
    import numpy as np
    import torch
    from rdkit import Chem
    from transformers import T5EncoderModel, T5Tokenizer
    from .adapters import by_endpoint, module_path

    root = assets/"06_UniKP"
    source = root/"source/UniKP-HEAD"
    module_path(source)
    from build_vocab import WordVocab
    from pretrain_trfm import TrfmSeq2seq
    from utils import split

    sys.modules["__main__"].WordVocab = WordVocab
    vocab = WordVocab.load_vocab(str(source/"vocab.pkl"))
    transformer = TrfmSeq2seq(len(vocab), 256, len(vocab), 4)
    transformer.load_state_dict(torch.load(source/"trfm_12_23000.pkl", map_location="cpu"))
    transformer.eval()
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = T5Tokenizer.from_pretrained(config["prott5"], do_lower_case=False, local_files_only=True)
    encoder = T5EncoderModel.from_pretrained(config["prott5"], local_files_only=True).to(device).eval()

    failed = {r["prediction_id"]:"unparseable substrate" for r in inputs
              if Chem.MolFromSmiles(r["substrate"]) is None}
    ready = [row for row in inputs if row["prediction_id"] not in failed]
    mol, seq = {}, {}
    with torch.inference_mode():
        for batch in batches(dict.fromkeys(r["substrate"] for r in ready), 128):
            tokens = []
            for smiles in batch:
                parts = split(smiles).split()
                if len(parts) > 218:
                    parts = parts[:109] + parts[-109:]
                ids = [3] + [vocab.stoi.get(token, 1) for token in parts] + [2]
                tokens.append(ids + [0]*(220-len(ids)))
            mat = transformer.encode(torch.tensor(tokens).transpose(0,1))
            mol.update(zip(batch,mat))
        for batch in batches(dict.fromkeys(r["sequence"] for r in ready), 2):
            trimmed = [s if len(s) <= 1000 else s[:500] + s[-500:] for s in batch]
            strings = [" ".join(re.sub("[UZOB]","X",s)) for s in trimmed]
            encoded = tokenizer(strings,padding=True,return_tensors="pt").to(device)
            hidden = encoder(**encoded).last_hidden_state
            for i, key in enumerate(batch):
                length = int(encoded.attention_mask[i].sum()) - 1
                seq[key] = hidden[i,:length].cpu().numpy().mean(axis=0,dtype=np.float64)

    names = {"kcat":"kcat", "km":"Km", "kcat_km":"kcat_Km"}
    result = {}
    for endpoint, group in by_endpoint(ready):
        with (root/"weights"/f"UniKP for {names[endpoint]}.pkl").open("rb") as stream:
            model = pickle.load(stream)
        for batch in batches(group, 2048):
            matrix = np.stack([np.concatenate((mol[r["substrate"]],seq[r["sequence"]])) for r in batch])
            result.update(zip((r["prediction_id"] for r in batch), model.predict(matrix).tolist()))
    return result,failed


def ezspecificity(inputs, assets, work, config):
    from .adapters import by_feature_set

    scores = {}
    for name, group in by_feature_set(inputs):
        folder = work / (name or "default")
        folder.mkdir()
        feature_dir = Path(config["ezspecificity_feature_sets"][name]) if name else None
        scores.update(ezspecificity_feature_set(group, assets, folder, config, feature_dir))
    return scores, {}


def ezspecificity_feature_set(inputs, assets, work, config, feature_dir):
    import os
    import torch
    from easydict import EasyDict
    from .adapters import module_path

    source = assets/"04_EZSpecificity/source"
    module_path(source/"src")
    from main_testing import generate_prediction
    from utils import load_config

    settings = load_config(config["ezspecificity_config"])
    if feature_dir is not None:
        settings.data = EasyDict(
            tag="benchmark1", representer="structure_sequence",
            enzyme_lmdb_path=str(feature_dir / "enzyme_features.lmdb"),
            reaction_lmdb_path=str(feature_dir / "reaction_features.lmdb"),
            grover_path=str(feature_dir / "grover_fingerprint.lmdb"),
            morgan_path=str(feature_dir / "morgan_fingerprint.npy"),
            structure_processed_path=str(feature_dir / "structure_features.lmdb"),
            sequence_processed_path=str(feature_dir / "str_features.lmdb"),
            pdb_dir=str(feature_dir / "Structure/str_tmp_data/pocket"),
            ligand_dir=str(feature_dir / "Structure/str_tmp_data/ligand"),
            high_quality_id_path=str(feature_dir / "high_quality_id.txt"),
            full_data=False, fake_sequence_ratio=0, sample_weight=[1.0, 1.0],
            batch_size=16, max_substrate_length=280, max_enzyme_length=1450,
            features=["morgan", 1024, "grover_mean", 4885], atom_features=["grover", 2400],
        )
    checkpoint = source/"saved_model/model_v2/run_0/models/best-checkpoint.ckpt"
    if file_hash(checkpoint) != "8d06328e9cb9d16465f2ff27f1b930ce0f4c6f438e7a36b7087ed30a3eb7d22b":
        raise ValueError("EZSpecificity checkpoint differs from the reproduced v2 weights")
    staged = work/"weights/run_0/models"
    staged.mkdir(parents=True)
    (staged/checkpoint.name).symlink_to(checkpoint.resolve(strict=True))
    path = work/"pairs.csv"
    fields = ("Enzyme Index","Substrate Index","Dock Index","Label")
    features = {tuple(int(row[name]) for name in ("enzyme_index", "substrate_index", "dock_index")):
                row for row in inputs}
    if len(features) != len(inputs):
        raise ValueError("EZSpecificity feature indices must identify one input")
    # The native loader requires the label stored in the feature pack.
    # Benchmark metrics use the experimental labels from observations.csv.
    write_csv(path, fields, (dict(zip(fields, (*key, row.get("native_label", 0))))
                             for key, row in features.items()))
    settings.data.train_data_path = [str(path)]
    settings.data.val_data_path = [str(path)]
    settings.data.test_data_path = [str(path)]
    settings.data.log_dir = [str(work/"weights")]
    settings.device = torch.device("cuda")
    previous = Path.cwd()
    try:
        os.chdir(work)
        output = generate_prediction(settings)
    finally:
        os.chdir(previous)
    scores = {}
    for _, row in output.iterrows():
        key=tuple(int(row[k]) for k in fields[:-1])
        identifier=features[key]["prediction_id"]
        if identifier in scores:
            raise ValueError("EZSpecificity returned duplicate feature indices")
        scores[identifier]=float(row["score"])
    return scores


def dekp(inputs, assets, work, config):
    import joblib
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import T5Tokenizer
    from .adapters import by_endpoint, module_path

    root = assets/"07_DEKP/experiments"
    source = root/"code"
    module_path(source)
    from Encode.extract_pdb_feature import get_graph_fea
    from pretrain_reproduce import KcatDataset, MetaDecoder, graph_collate_fn
    from tokenizer import MolTranBertTokenizer

    def embeddings(path):
        with Path(path).open("rb") as stream:
            return pickle.load(stream)

    protein_tokenizer = T5Tokenizer.from_pretrained(str(source/"prot_t5_xl_uniref50"),local_files_only=True)
    ligand_tokenizer = MolTranBertTokenizer(str(source/"bert_vocab.txt"))
    errors, results, graphs = {}, {}, {}
    device = torch.device(config.get("device","cuda" if torch.cuda.is_available() else "cpu"))

    class PredictionDataset(KcatDataset):
        def __init__(self, rows, dimensions):
            self.seq_tokenzier, self.smi_tokenzier = protein_tokenizer, ligand_tokenizer
            self.max_prolen, self.max_smi_len = dimensions
            self.seq = [r["sequence"] for r in rows]
            self.smi = [r["substrate"] for r in rows]
            self.identifiers = [r["prediction_id"] for r in rows]
            self.sequences = self.seq
            self.y = [0.] * len(rows)
            self.ec_numbers = self.types = [""] * len(rows)
            self.graphlist = [graphs[r["pdb"]] for r in rows]
            self.concat_fea = [np.concatenate((np.asarray(trfm[smi]).reshape(-1),
                                               np.asarray(t5[seq]).reshape(-1)))
                               for seq,smi in zip(self.seq,self.smi)]

    for endpoint, group in by_endpoint(inputs):
        t5_path = config.get("dekp_t5_feature_sets", {}).get(endpoint) or config["dekp_t5_features"]
        smiles_path = config.get("dekp_smiles_feature_sets", {}).get(endpoint) or config["dekp_smiles_features"]
        t5, trfm = embeddings(t5_path), embeddings(smiles_path)
        task = "Km" if endpoint == "km" else "kcat"
        run = root/task/"runs/seed3407_bs256"
        parameters = json.loads((run/"config.json").read_text())
        keys = ("seq_vocab_size","smi_vocab_size","feature_dim_list","hidden","num_layers",
                "protein_len","smi_len","dropout","kernel_size")
        model = MetaDecoder(**{key:parameters[key] for key in keys}).to(device)
        model.load_state_dict(torch.load(run/"best.pt",map_location="cpu"),strict=True)
        model.eval()
        regressor = joblib.load(run/"ET_latent.joblib")
        ready = []
        for row in group:
            key, seq, smi = row["prediction_id"], row["sequence"], row["substrate"]
            if seq not in t5 or smi not in trfm:
                errors[key] = "missing exact embedding"
            elif len(seq)+1>parameters["protein_len"] or len(smi)+2>parameters["smi_len"]:
                errors[key] = "exceeds model token length"
            else:
                pdb = row["pdb"]
                if pdb not in graphs:
                    try:
                        graphs[pdb] = get_graph_fea(pdb)
                    except (ValueError, KeyError, IndexError) as exc:
                        errors[key] = f"invalid structure graph: {exc}"
                        continue
                ready.append(row)
        loader = DataLoader(PredictionDataset(ready,(parameters["protein_len"],parameters["smi_len"])),
                            batch_size=256,shuffle=False,collate_fn=graph_collate_fn)
        torch.manual_seed(3407)
        with torch.inference_mode():
            for graph, protein, ligand, feature, _, keys, *_ in loader:
                model(graph.to(device),protein.to(device),ligand.to(device),feature.to(device))
                scores = regressor.predict(model.encode().detach().cpu().numpy()).tolist()
                results.update(zip(keys,scores))
    return results,errors
