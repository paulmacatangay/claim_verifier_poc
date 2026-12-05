"""Phase 8 diagnostic runner. No extraction, no audit writes, no model tuning."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone

EXPECTED_CORPUS = "5faf0515b610d12732133568d0898611b8b18deb7a89f56d3abb971c716378af"
EXPECTED_SOURCE = "451cbba555cdf28b24b4ca4438ed25226a69a44c3de6e2feee54cbe0a9191217"
LABELS = ("Supported", "Contradicted", "Insufficient Evidence")
RELATIONS = ("entailment", "contradiction", "neutral")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def keyed(rows):
    result = {r["claim_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate claim IDs")
    return result


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_refs(refs, claim_ids, passage_ids, draft):
    if set(refs) != set(claim_ids):
        raise ValueError("Reference and claim IDs must match exactly")
    for r in refs.values():
        if r.get("annotation_status") != ("draft" if draft else "adjudicated"):
            raise ValueError("Use --draft only for constructor suggestions. Otherwise every reference must be adjudicated.")
        label = r["reference_label"]
        gold = r["relevant_passage_ids"]
        pairs = r["pairs"]
        if label not in LABELS or not r.get("rationale", "").strip():
            raise ValueError(f"Missing label or rationale: {r['claim_id']}")
        if len(set(gold)) != len(gold) or not set(gold) <= passage_ids:
            raise ValueError(f"Invalid evidence IDs: {r['claim_id']}")
        if (label == LABELS[2]) != (not gold):
            raise ValueError("S/C require sufficient reference evidence; I has no sufficient reference passage IDs")
        ids = [p["passage_id"] for p in pairs]
        if not pairs or len(ids) != len(set(ids)) or not set(ids) <= passage_ids:
            raise ValueError("Each claim needs unique valid diagnostic passage pairs")
        if any(p["relation"] not in RELATIONS for p in pairs):
            raise ValueError("Pair relation must be entailment, contradiction, or neutral")
        if not set(gold) <= set(ids):
            raise ValueError("Annotate each relevant passage's individual NLI relationship")
        if label != LABELS[2] and not any(
            p["passage_id"] in gold and p["relation"] == ("entailment" if label == LABELS[0] else "contradiction")
            for p in pairs
        ):
            raise ValueError("Pilot requires at least one independently sufficient S/C passage")
        if label == LABELS[2] and any(p["relation"] != "neutral" for p in pairs):
            raise ValueError("I claims must have only neutral diagnostic pairs; resolve annotation conflicts first")


def score_dict(score):
    import math
    d = {k: float(getattr(score, k)) for k in RELATIONS}
    if any(not math.isfinite(v) or v < 0 or v > 1 for v in d.values()) or abs(sum(d.values())-1) > 1e-5:
        raise ValueError(f"Invalid real NLI probabilities: {d}")
    d["argmax"] = max(RELATIONS, key=d.get)
    return d


def score_batch(nli, passages, claim):
    scores = nli.score([p.text for p in passages], claim)
    if len(scores) != len(passages):
        raise ValueError("NLI response length does not match premises")
    for s in scores:
        score_dict(s)
    return scores


def evaluate_one(claim, ref, retriever, nli, by_id, cfg, mode):
    from verifier.decision import decide
    text = claim["claim"]
    row = {"claim_id": claim["claim_id"], "claim": text}
    if mode in ("retrieval", "full", "all"):
        start = time.perf_counter()
        hits = retriever.retrieve(text)
        retrieval_ms = (time.perf_counter()-start)*1000
        if len(hits) != 5:
            raise ValueError("Fixed Top-5 requires five retrieved passages")
        row["retrieval_ms"] = retrieval_ms
        row["retrieved"] = [
            {**{k:getattr(h,k) for k in ("rank","bm25","dense","bm25_norm","dense_norm","fused")},
             "passage_id":h.passage.passage_id,"locator":h.passage.locator()} for h in hits]
        if mode in ("full","all"):
            start = time.perf_counter()
            scores = score_batch(nli,[h.passage for h in hits],text)
            d = decide(scores,cfg.tau_entail,cfg.tau_contra)
            row["verification_ms"] = retrieval_ms + (time.perf_counter()-start)*1000
            row["decision"] = asdict(d)
            row["decision"]["review_flag"] = d.review_flag
            decisive = d.best_entail_index if d.label==LABELS[0] else d.best_contra_index if d.label==LABELS[1] else None
            row["decision"]["decisive_passage_id"] = hits[decisive].passage.passage_id if decisive is not None else None
            for i,(ev,s) in enumerate(zip(row["retrieved"],scores)):
                ev.update(score_dict(s))
                ev["is_decisive"] = i==decisive
    # Reference labels/IDs never determine the full-pipeline retrieval or verdict.
    if mode in ("nli","all"):
        pairs = ref["pairs"]
        scores = score_batch(nli,[by_id[p["passage_id"]] for p in pairs],text)
        row["selected_pairs"] = [{**p,**score_dict(s)} for p,s in zip(pairs,scores)]
    if ref is not None:
        row["reference_label"] = ref["reference_label"]
        row["relevant_passage_ids"] = ref["relevant_passage_ids"]
    return row


def ratio(a,b):
    return a/b if b else None


def summarize(rows, adjudicated):
    out={"claims":len(rows),"metrics_status":"adjudicated pilot" if adjudicated else "unannotated or draft; no correctness metrics"}
    if not rows:
        return out
    full=[r for r in rows if "decision" in r]
    pairs=[p for r in rows for p in r.get("selected_pairs",[])]
    if full:
        out["prediction_counts"]={l:sum(r["decision"]["label"]==l for r in full) for l in LABELS}
        out["conflicts"]=sum(r["decision"]["conflict_flag"] for r in full)
        out["retrieved_pair_evaluations"]=sum(len(r["retrieved"]) for r in full)
        out["mean_verification_ms"]=sum(r["verification_ms"] for r in full)/len(full)
    out["selected_pair_evaluations"]=len(pairs)
    if not adjudicated:
        return out
    retrieval=[r for r in rows if "retrieved" in r and r["relevant_passage_ids"]]
    if retrieval:
        fractions=[len({e["passage_id"] for e in r["retrieved"]}&set(r["relevant_passage_ids"]))/len(r["relevant_passage_ids"]) for r in retrieval]
        out.update(retrieval_reference_claims=len(retrieval),recall_at_5=sum(fractions)/len(fractions),hit_at_5=sum(x>0 for x in fractions)/len(fractions))
    if pairs:
        out["selected_pair_argmax_accuracy"]=sum(p["argmax"]==p["relation"] for p in pairs)/len(pairs)
        out["selected_pair_confusion"]={a:{b:sum(p["relation"]==a and p["argmax"]==b for p in pairs) for b in RELATIONS} for a in RELATIONS}
    if full:
        cm={a:{b:sum(r["reference_label"]==a and r["decision"]["label"]==b for r in full) for b in LABELS} for a in LABELS}
        f1={}
        for l in LABELS:
            tp=cm[l][l]
            fp=sum(cm[a][l] for a in LABELS if a!=l)
            fn=sum(cm[l][b] for b in LABELS if b!=l)
            f1[l]={"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn)}
        out["confusion_matrix"]=cm
        out["accuracy"]=sum(cm[l][l] for l in LABELS)/len(full)
        out["per_class"]=f1
        out["macro_f1"]=sum(f1[l]["f1"] or 0 for l in LABELS)/3
        out["false_acceptance_rate"]=ratio(sum(cm[l][LABELS[0]] for l in LABELS[1:]),sum(sum(cm[l].values()) for l in LABELS[1:]))
        out["correct_definitive_verdicts_with_decisive_passage_in_reference_set"]=sum(
            r["decision"]["label"]==r["reference_label"]!=LABELS[2] and r["decision"]["decisive_passage_id"] in r["relevant_passage_ids"] for r in full)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.phase4.json")
    parser.add_argument("--claims",default="data/benchmarks/phase8/pilot_claims.jsonl")
    parser.add_argument("--references",help="Adjudicated reference JSONL, or draft key with --draft")
    parser.add_argument("--draft",action="store_true",help="Use provisional reference pairs; suppress correctness metrics")
    parser.add_argument("--mode",choices=["retrieval","nli","full","all"],default="all")
    parser.add_argument("--limit",type=int,help="Smoke-test first N claims only")
    parser.add_argument("--out",required=True)
    a=parser.parse_args()
    if a.draft and not a.references:
        parser.error("--draft requires --references")
    if a.mode in ("nli","all") and not a.references:
        parser.error("Selected-evidence NLI needs --references")
    if a.limit is not None and a.limit<1:
        parser.error("--limit must be positive")
    dest=Path(a.out)
    if dest.exists():
        parser.error("Output already exists; choose a new filename")
    import numpy as np
    from verifier.config import Config
    from verifier.textbook import load_passages
    from verifier.retrieve import Retriever, make_encoder
    from verifier.nli import make_nli
    cfg=Config.load(Path(a.config))
    if cfg.backend!="real" or cfg.top_k!=5 or cfg.only_chapters!=[5] or cfg.exclude_sections:
        raise ValueError("Use real, fixed Top-5, complete corrected Chapter 5 corpus")
    if cfg.tuned or (cfg.alpha,cfg.tau_entail,cfg.tau_contra)!=(.5,.8,.8):
        raise ValueError("Phase 8 uses untuned Phase 5/6 parameter values")
    if (cfg.dense_model,cfg.nli_model)!=("sentence-transformers/all-MiniLM-L6-v2","cross-encoder/nli-deberta-v3-base"):
        raise ValueError("Phase 8 requires the original models")
    if (cfg.bm25_k1,cfg.bm25_b,cfg.bm25_epsilon)!=(1.5,.75,.25):
        raise ValueError("Use the original BM25 settings")
    idx=Path(cfg.index_dir)
    manifest=json.loads((idx/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("source_sha256")!=EXPECTED_SOURCE or manifest.get("encoder")!=cfg.dense_model:
        raise ValueError("Unexpected textbook or index encoder")
    raw=read_jsonl(idx/"passages.jsonl")
    if digest(raw)!=EXPECTED_CORPUS:
        raise ValueError("Corpus differs from the uploaded 191-passage pilot source; do not reuse these evidence IDs")
    passages=load_passages(idx/"passages.jsonl")
    by_id={p.passage_id:p for p in passages}
    if len(passages)!=191 or len(by_id)!=191:
        raise ValueError("Unexpected passage count or duplicate IDs")
    claims=read_jsonl(a.claims)
    ids=keyed(claims)
    if not claims or any(not isinstance(c["claim"],str) or not c["claim"].strip() for c in claims):
        raise ValueError("Nonempty atomic claims required")
    refs=keyed(read_jsonl(a.references)) if a.references else {}
    if a.references:
        validate_refs(refs,ids,set(by_id),a.draft)
        for cid, ref in refs.items():
            if "claim" in ref and ref["claim"] != ids[cid]["claim"]:
                raise ValueError(f"Reference text differs from input: {cid}")
    retriever=None
    if a.mode!="nli":
        embeddings=np.load(idx/"embeddings.npy",allow_pickle=False)
        if embeddings.shape!=(191,384) or not np.isfinite(embeddings).all():
            raise ValueError("Expected finite 191 x 384 embedding matrix")
        retriever=Retriever(passages,embeddings,make_encoder(cfg),cfg)
    nli=make_nli(cfg) if a.mode!="retrieval" else None
    selected=claims[:a.limit] if a.limit is not None else claims
    rows=[]
    for i,c in enumerate(selected,1):
        rows.append(evaluate_one(c,refs.get(c["claim_id"]),retriever,nli,by_id,cfg,a.mode))
        print(f"{i}/{len(selected)} {c['claim_id']}",flush=True)
    report={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"mode":a.mode,
            "annotation_status":"draft" if a.draft else "adjudicated" if a.references else "none",
            "subset":a.limit is not None,"config":cfg.to_dict(),"corpus_sha256":EXPECTED_CORPUS,
            "claims_sha256":digest(claims),"reference_sha256":digest(list(refs.values())) if refs else None,
            "python":platform.python_version(),"platform":platform.platform(),
            "timing_scope":"retrieval plus batched NLI and decision; excludes model load, selected pairs and audit I/O",
            "summary":summarize(rows,bool(a.references and not a.draft)),"claims":rows}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(report["summary"],indent=2))
    print(f"Saved {dest}")


if __name__=="__main__":
    main()
