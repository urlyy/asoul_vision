"""Fit the selected model and report held-out recognition and few-shot enrollment."""
import json
from pathlib import Path
import numpy as np
from .data import is_test_record, records, rgb
from .extract import extract, load_features, load_palettes, save_npz
from .features import normalized
from .member import choose_identity_threshold, fit_member, recognize_members
from .neural import NeuralOutfits
from .palette import build_palette_bank, outfit_family, transform_palette
from .recognition import predict_features, project_outfits, whiten_outfits
from .training import build_wardrobe, calibrate_outfits, fit, known_queries, macro, metrics


def few_shot(data,features,model,novel,seed=20261206,*,palettes=None,names=None):
    rng=np.random.default_rng(seed)
    result={}
    for k in (1,3,5,10,20):
        eligible=[c for c in novel if ((data[:,1]==c)&(data[:,2]=="train")).sum()>=k
                  and ((data[:,1]==c)&(data[:,2]=="test")).any()]
        if not eligible:
            continue
        query=np.isin(data[:,1],eligible)&(data[:,2]=="test")
        trials=[]
        for _ in range(10):
            refs=[]; global_refs=[]; palette_refs=[]; owners=[]
            for c in eligible:
                ix=np.flatnonzero((data[:,1]==c)&(data[:,2]=="train"))
                take=rng.choice(ix,k,replace=False)
                refs.append(normalized(project_outfits(features[take], model).mean(0)))
                if "outfit_whitening" in model:
                    global_refs.append(normalized(whiten_outfits(features[take], model).mean(0)))
                if palettes is not None:
                    profiles = transform_palette(palettes[take], model["outfit_palette_weights"])
                    palette_refs.append(normalized(profiles.mean(0)))
                owners.append(data[ix[0],0])
            expanded={**model,"refs":np.vstack([model["refs"],refs]),
                      "ref_labels":np.r_[model["ref_labels"],np.array(eligible)],
                      "ref_members":np.r_[model["ref_members"],np.array(owners)]}
            if global_refs:
                expanded["whitened_refs"] = np.vstack([model["whitened_refs"], global_refs])
            if palette_refs:
                expanded["outfit_palette_refs"] = np.vstack([model["outfit_palette_refs"], palette_refs])
                expanded["outfit_families"] = np.r_[model["outfit_families"],
                                                    [outfit_family(names[label]) for label in eligible]]
            obs=known_queries(data[query],features[query],expanded,
                              palettes[query] if palettes is not None else None)
            trials.append(metrics(data[query],obs,expanded))
        result[str(k)]=dict(classes=len(eligible),queries=int(query.sum()),trials=10,
            macro_top1=float(np.mean([r["macro_top1"] for r in trials])),
            correct_reported=float(np.mean([r["macro_correct_reported"] for r in trials])))
    return result


def train(dataset,cache,output,production=False):
    dataset=Path(dataset)
    extract(dataset,cache)
    data,ident,features=load_features(dataset,cache)
    palettes = load_palettes(dataset, cache)
    names = {entry["id"]: entry["name"] for entry in json.loads((dataset/"outfits.json").read_text("utf8"))}
    novel=json.loads((dataset/"novel.json").read_text("utf8"))
    training=(data[:,2]=="train")&~np.isin(data[:,1],novel)
    validation=data[:,2]=="val"
    if not training.any() or not validation.any():
        raise ValueError("Training and validation splits are required")
    model=fit(data,ident,features,training,palettes,names)
    values = calibrate_outfits(data[validation], features[validation], model, palettes=palettes[validation])
    model["member_prescreen"] = .735
    model["member_threshold"] = choose_identity_threshold(data, ident, features, training, validation)
    print(json.dumps({"validation": values, "member_threshold": model["member_threshold"]}, ensure_ascii=False))
    if production:
        model.update(fit_member(ident, data, features))
        model.update(build_wardrobe(data, features, model))
        model.update(build_palette_bank(data, palettes, model["ref_labels"], model["outfit_palette_weights"], names))
    save_npz(output,**model)


def evaluate(dataset,cache,snapshot):
    dataset=Path(dataset)
    rows,identity,garment=load_features(dataset,cache)
    test=rows[:,2]=="test"
    with np.load(snapshot,allow_pickle=False) as archive:
        model=dict(archive)
    if "neural_mobile_onnx" in model:
        test = np.asarray([is_test_record(row, model) for row in records(dataset) for _ in row["people"]])
        return evaluate_neural(dataset, rows[test], identity[test], garment[test], model)
    palettes = load_palettes(dataset, cache) if "outfit_palette_weights" in model else None
    color = palettes[test] if palettes is not None else None
    obs=known_queries(rows[test],garment[test],model,color)
    values=metrics(rows[test],obs,model)
    pipeline=predict_features(identity[test],garment[test],model,color)
    known=np.isin(rows[test,1],model["ref_labels"])
    values["member_accuracy"]=float(np.mean([p["member"]==r[0] for p,r in zip(pipeline,rows[test])]))
    values["member_rejection_rate"] = float(np.mean([p["member"] is None for p in pipeline]))
    values["macro_joint_correct_on_gt_boxes"]=macro(known,rows[test,1],np.array([p["member"]==r[0] and p["outfit_id"]==r[1] for p,r in zip(pipeline,rows[test])]))
    novel=json.loads((dataset/"novel.json").read_text("utf8"))
    if "member_refs" in model:
        values["member_leave_one_out"] = evaluate_members(rows, identity, garment, novel, model)
    names = {entry["id"]: entry["name"] for entry in json.loads((dataset/"outfits.json").read_text("utf8"))}
    values["few_shot"]=few_shot(rows,garment,model,novel,palettes=palettes,names=names)
    return values


def evaluate_neural(dataset, rows, identity, appearance, model):
    """Measure outfit scoring on labeled boxes and full member verification separately."""
    network = NeuralOutfits(model)
    members, confidence, accepted = recognize_members(identity, model, appearance)
    rank, reported, end_to_end = [], [], []
    patches = []

    def classify(batch, offset):
        take = slice(offset, offset + len(batch))
        labeled = network.classify(batch, rows[take, 0], confidence[take], include_rank=True)
        rank.extend(p.get("_ranked_outfit") for p in labeled)
        reported.extend(p["outfit_id"] for p in labeled)
        end_to_end.extend(ok and member == truth[0] and p["outfit_id"] == truth[1]
                          for p, truth, member, ok in zip(labeled, rows[take], members[take], accepted[take]))

    for row in records(dataset):
        if not is_test_record(row, model):
            continue
        image = rgb(dataset / row["image"])
        for person in row["people"]:
            x, y, right, bottom = person["box"]
            patches.append(image[y:bottom, x:right])
        if len(patches) >= 12:
            classify(patches, len(reported))
            patches.clear()
    if patches:
        classify(patches, len(reported))
    assert len(reported) == len(rows)
    truth = rows[:, 1]
    known = np.isin(truth, model["neural_labels"])
    named = np.array([name is not None for name in reported])
    correct = np.array(reported, dtype=object) == truth
    return dict(n=len(rows), registered=int(known.sum()), unregistered=int((~known).sum()),
                macro_top1=macro(known, truth, np.array(rank, dtype=object) == truth),
                macro_correct_reported=macro(known, truth, correct),
                macro_wrong_reported=macro(known, truth, named & ~correct),
                macro_unknown_false_accept=macro(~known, truth, named),
                correct_reported=int((known & correct).sum()),
                unknown_false_accept=int((~known & named).sum()),
                member_accuracy=float((accepted & (members == rows[:, 0])).mean()),
                member_rejection_rate=float((~accepted).mean()),
                macro_joint_correct_on_gt_boxes=macro(known, truth, np.array(end_to_end)))


def evaluate_members(rows, identity, appearance, novel, snapshot):
    """Test the frozen gate with each of the five members treated as unfamiliar."""
    train = (rows[:, 2] == "train") & ~np.isin(rows[:, 1], novel)
    test = rows[:, 2] == "test"
    positives = correct = unknown = false_accept = 0
    for withheld in np.unique(rows[train, 0]):
        enrolled = train & (rows[:, 0] != withheld)
        if not enrolled.any():
            continue
        selected = appearance[enrolled] if "appearance_identity_coef" in snapshot else None
        model = fit_member(identity[enrolled], rows[enrolled], selected)
        model["member_threshold"] = snapshot["member_threshold"]
        if "member_prescreen" in snapshot:
            model["member_prescreen"] = snapshot["member_prescreen"]
        matches, _, accepted = recognize_members(identity[test], model, appearance[test])
        outsider = rows[test, 0] == withheld
        unknown += int(outsider.sum())
        false_accept += int((accepted & outsider).sum())
        positives += int((~outsider).sum())
        correct += int((accepted & ~outsider & (matches == rows[test, 0])).sum())
    return dict(unknown=unknown, false_accept=false_accept, known=positives, correct=correct)
