"""python -m crown_training.train NAME --init CHECKPOINT [options]

Starts from an earlier checkpoint. SIGTERM saves and exits; --resume continues from the last save.
"""

import argparse, json, math, os, random, signal, time
import numpy as np, torch
from detectron2.data import build_detection_train_loader
from detectron2.data.samplers import TrainingSampler
from detectron2.modeling import build_model
from detectron2.utils.events import EventStorage
from .data import Mapper, oam_records, read_rgb, records, scale_for
from .metrics import score
from .model import checkpoint_arch, configuration, infer
from .paths import WORK


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--iters", type=int, default=8000)
    a.add_argument("--every", type=int, default=2000)
    a.add_argument("--init", required=True, help="checkpoint to start from")
    a.add_argument("--unfreeze", type=int, default=0)
    a.add_argument("--gsd", type=float, nargs=2, default=[0, 0])
    a.add_argument("--size", type=int, default=768)
    a.add_argument("--batch", type=int, default=2)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--blr", type=float, default=2e-5)
    a.add_argument("--color", action="store_true")
    a.add_argument("--mask-pool", type=int, default=14)
    a.add_argument("--seed", type=int, default=20261224)
    a.add_argument("--eval-scale", default="x1")
    a.add_argument("--arch", default="vits16")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--data", choices=["ygg", "oam"], default="ygg")
    a.add_argument("--resume", action="store_true")
    a = a.parse_args()
    run = WORK / "runs" / a.name
    run.mkdir(parents=True, exist_ok=a.resume)
    (run / "pid").write_text(str(os.getpid()))
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    net = build_model(configuration(arch=a.arch, unfreeze=a.unfreeze, mask_pool=a.mask_pool))
    s = torch.load(a.init, map_location="cpu", weights_only=False)
    w = s["model"]
    same = checkpoint_arch(s) == a.arch
    if not same:  # keep the new backbone; reuse the pyramid and heads wherever shapes match
        own = net.state_dict()
        w = {k: v for k, v in w.items() if ".dino." not in k and own[k].shape == v.shape}
        miss = [k for k in own if k not in w and ".dino." not in k]
        print("newly initialised", miss, flush=True)
    net.load_state_dict(w, strict=same)
    B = [p for p in net.backbone.dino.parameters() if p.requires_grad]
    ids = {id(p) for p in B}
    H = [p for p in net.parameters() if p.requires_grad and id(p) not in ids]
    groups = [dict(params=H, base=a.lr)] + ([dict(params=B, base=a.blr)] if B else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-4)
    sc = torch.amp.GradScaler("cuda")
    step = 0
    best = -1
    if a.resume:
        s = torch.load(run / "last.pth", map_location="cpu", weights_only=False)
        net.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sc.load_state_dict(s["scaler"])
        step = s["iteration"]
        best = s["best"]
        a.seed += step
    json.dump(
        {**vars(a), "tuned_backbone_params": sum(p.numel() for p in B), "resumed_from": step},
        open(run / f"config_{step:06d}.json", "w"),
        indent=1,
    )
    tr, val = records("train") if a.data == "ygg" else oam_records(), records("val")
    loader = iter(
        build_detection_train_loader(
            tr,
            mapper=Mapper(*a.gsd, a.size, a.color),
            total_batch_size=a.batch,
            num_workers=a.workers,
            sampler=TrainingSampler(len(tr), seed=a.seed),
        )
    )
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))

    def save(p):
        torch.save(
            dict(model=net.state_dict(), opt=opt.state_dict(), scaler=sc.state_dict(), iteration=step, best=best, args=vars(a)),
            str(p) + ".tmp",
        )
        os.replace(str(p) + ".tmp", p)

    t = time.time()
    L = []
    with EventStorage(step) as st, open(run / "log.jsonl", "a") as log:
        while step < a.iters and not stop:
            step += 1
            net.train()
            f = min(1, step / 300) * (0.5 * (1 + math.cos(math.pi * step / a.iters)) * 0.98 + 0.02)
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                l = net(next(loader))
                loss = sum(l.values())
            assert torch.isfinite(loss), l
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(H + B, 1.0)
            sc.step(opt)
            sc.update()
            st.step()
            L.append(float(loss.detach()))
            if step % 100 == 0:
                log.write(
                    json.dumps(
                        dict(
                            it=step,
                            loss=float(np.mean(L[-100:])),
                            sec=round(time.time() - t),
                            peak=round(torch.cuda.max_memory_allocated() / 2**20),
                            **{k: round(float(v), 4) for k, v in l.items()},
                        )
                    )
                    + "\n"
                )
                log.flush()
            if step % a.every == 0 or step == a.iters:
                net.eval()
                pr = {r["image_id"]: infer(net, read_rgb(r["file_name"]), scale_for(r, a.eval_scale)) for r in val}
                torch.cuda.empty_cache()
                o, rows = score("val", val, pr)
                json.dump(dict(at50=o, rows=rows), open(run / f"val_{step:06d}.json", "w"))
                print(
                    a.name,
                    step,
                    f"loss {np.mean(L[-500:]):.3f} AP {o['AP']:.2f} AP50 {o['AP50']:.2f} AP75 {o['AP75']:.2f} P {o['P']:.3f} R {o['R']:.3f} F1 {o['F1']:.4f} bIoU {o['boundary_iou_30cm']:.3f} {time.time() - t:.0f}s",
                    flush=True,
                )
                if o["AP"] > best:
                    best = o["AP"]
                    save(run / "best.pth")
                save(run / "last.pth")
    if stop:
        save(run / "last.pth")
        print("STOPPED at", step, flush=True)
    else:
        print("DONE best AP", best, flush=True)


if __name__ == "__main__":
    main()
