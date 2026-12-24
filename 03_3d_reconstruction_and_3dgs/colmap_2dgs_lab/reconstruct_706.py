"""706 实验室全景切片（5 视角 × 16 时刻 = 80 视图）PyCOLMAP 4.2.1 标定多机位稀疏重建脚本。

说明：
  采用 CPU-only 标定相机组（rig）模式估计无尺度稀疏几何与相机位姿，为后续 2DGS 表面网格训练
  提供初始化点云（2,502 初始点）与外参，全程不修改源图像。
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

from PIL import Image
import pycolmap as colmap


VIEWS = ("front", "right", "back", "left", "up")


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def inputs(dataset):
    groups, records = [], []
    for view in VIEWS:
        names = sorted((dataset / "images" / view).glob("*.jpg"))
        if not names:
            raise ValueError(f"No input images for {view}")
        groups.append({p.name for p in names})
        for path in names:
            with Image.open(path) as im:
                if im.size != (1024, 1024):
                    raise ValueError(f"Unexpected image dimensions: {path}, {im.size}")
            stat = path.stat()
            records.append(dict(name=path.relative_to(dataset / "images").as_posix(),
                                bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
    if not all(names == groups[0] for names in groups):
        raise ValueError("View folders must have matching timestamp filenames")
    rigs = json.loads((dataset / "rig_config.json").read_text())
    if len(rigs) != 1:
        raise ValueError("Expected exactly one panorama rig")
    rigs[0]["cameras"] = [c for c in rigs[0]["cameras"]
                          if c["image_prefix"].rstrip("/") in VIEWS]
    if len(rigs[0]["cameras"]) != len(VIEWS):
        raise ValueError("Missing calibration for one or more views")
    return records, rigs, len(groups[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path(str(Path.home() / 'robot_ws/simrecon/data/706_pilot')))
    parser.add_argument("--output", type=Path,
                        default=Path(str(Path.home() / 'robot_ws/simrecon/output/706_sfm_pilot')))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-features", type=int, default=4096)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse this run's database and completed stages")
    parser.add_argument("--check", action="store_true",
                        help="Validate inputs and API without creating output or reconstructing")
    args = parser.parse_args()
    if args.threads < 1 or args.max_features < 128:
        raise ValueError("Positive threads and at least 128 features are required")
    if colmap.__version__ != "4.2.1":
        raise RuntimeError(f"Validated for PyCOLMAP 4.2.1, found {colmap.__version__}; review API first")
    dataset, output = args.dataset.resolve(), args.output.resolve()
    records, rigs, num_times = inputs(dataset)
    config = dict(dataset=str(dataset), images=records, rigs=rigs,
                  pycolmap_version=colmap.__version__, threads=args.threads,
                  max_features=args.max_features, side_bottom_mask_fraction=.12,
                  excluded_views=["down"])
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    # Check the actual installed API and options without loading a model or GPU.
    reader = colmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = "512,512,511.5,511.5"
    extraction = colmap.FeatureExtractionOptions()
    extraction.num_threads = args.threads
    extraction.use_gpu = False
    extraction.max_image_size = 1024
    extraction.sift.max_num_features = args.max_features
    matching = colmap.FeatureMatchingOptions()
    matching.num_threads = args.threads
    matching.use_gpu = False
    matching.skip_image_pairs_in_same_frame = True
    mapping = colmap.IncrementalPipelineOptions()
    mapping.num_threads = args.threads
    mapping.ba_use_gpu = False
    mapping.ba_refine_focal_length = False
    mapping.ba_refine_principal_point = False
    mapping.ba_refine_extra_params = False
    mapping.ba_refine_sensor_from_rig = False
    mapping.mapper.abs_pose_refine_focal_length = False
    mapping.mapper.abs_pose_refine_extra_params = False
    mapping.mapper.num_threads = args.threads
    mapping.random_seed = 0
    parsed_rigs = colmap.read_rig_config(dataset / "rig_config.json")
    if len(parsed_rigs) != 1:
        raise ValueError("Invalid rig calibration")
    print(f"PREFLIGHT OK: {len(records)} images, {num_times} timestamps, "
          f"{len(VIEWS)} calibrated views, CPU/{args.threads} threads", flush=True)
    print("Coarse masks: exclude down view; suppress bottom 12% of side views. "
          "Review masks before using this as a final reconstruction.", flush=True)
    if args.check:
        print("CHECK ONLY: no output created and no reconstruction started", flush=True)
        return
    if output.exists() and not args.resume:
        raise FileExistsError(f"Output already exists. Use --resume for the same run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is already using this output directory")
        run_path = output / "run_config.json"
        if run_path.exists():
            previous = json.loads(run_path.read_text())
            if previous["fingerprint"] != fingerprint:
                raise ValueError("Inputs/options changed; use a separate output directory")
        else:
            if (output / "database.db").exists():
                raise ValueError("Refusing to reuse an untracked database")
            write_json(run_path, dict(fingerprint=fingerprint, config=config))
        state_path = output / "status.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"completed_stage": 0}
        if state.get("status") == "complete":
            print((output / "report.json").read_text(), flush=True)
            return
        stage = state.get("completed_stage", 0)
        started = time.monotonic()

        def status(name, completed=None, **details):
            nonlocal stage
            if completed is not None:
                stage = completed
            write_json(state_path, dict(status=name, completed_stage=stage,
                                        elapsed_this_run_s=time.monotonic() - started, **details))
            print(f"STAGE: {name}", flush=True)

        try:
            mask_root = output / "masks"
            for record in records:
                name = record["name"]
                path = mask_root / (name + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                mask = Image.new("L", (1024, 1024), 255)
                if not name.startswith("up/"):
                    mask.paste(0, (0, int(1024 * .88), 1024, 1024))
                mask.save(path)
            rig_path = output / "rig_config.json"
            write_json(rig_path, rigs)
            reader.mask_path = mask_root
            database = output / "database.db"
            if stage < 1:
                status("extracting_features")
                colmap.extract_features(database, dataset / "images",
                                        image_names=[r["name"] for r in records],
                                        camera_mode=colmap.CameraMode.PER_FOLDER,
                                        reader_options=reader, extraction_options=extraction,
                                        device=colmap.Device.cpu)
                status("features_complete", completed=1)
            if stage < 2:
                status("configuring_rig")
                with colmap.Database.open(database) as db:
                    colmap.apply_rig_config(colmap.read_rig_config(rig_path), db)
                status("rig_complete", completed=2)
            if stage < 3:
                status("matching_features")
                colmap.match_exhaustive(database, matching_options=matching,
                                        device=colmap.Device.cpu)
                status("matching_complete", completed=3)
            status("mapping")
            sparse = output / "sparse"
            sparse.mkdir(exist_ok=True)
            models = colmap.incremental_mapping(database, dataset / "images", sparse,
                                                options=mapping)
            if not models:
                raise RuntimeError("No reconstruction found. Inspect overlap/masks and add source frames; "
                                   "do not proceed to 2DGS using an empty model.")
            best_id, best = max(models.items(), key=lambda item:
                                (item[1].num_reg_frames(), item[1].num_reg_images(),
                                 item[1].num_points3D()))
            best.export_PLY(output / "sparse_points.ply")
            registered = {best.images[i].name for i in best.reg_image_ids()}
            report = dict(pycolmap_version=colmap.__version__, gpu_used=False,
                          input_images=len(records), input_timestamps=num_times,
                          used_views=list(VIEWS), disconnected_models=len(models),
                          best_model=str(sparse / str(best_id)),
                          registered_images=best.num_reg_images(),
                          registered_timestamps=best.num_reg_frames(),
                          points3D=best.num_points3D(),
                          mean_reprojection_error_px=best.compute_mean_reprojection_error(),
                          unregistered_images=[r["name"] for r in records if r["name"] not in registered],
                          metric_scale_calibrated=False, mesh_generated=False,
                          limitations=["Sparse pilot only; not a mesh or a USD scene.",
                                       "Down view excluded and side-view bottoms coarsely masked.",
                                       "Masks and panorama stitching still require visual review.",
                                       "Pixel reprojection error does not establish centimeter accuracy.",
                                       "Nested image names require review when integrating older 2DGS loaders."])
            write_json(output / "report.json", report)
            status("complete", completed=4)
            print(best.summary(), flush=True)
            print(json.dumps(report, indent=2), flush=True)
        except BaseException as exc:
            status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   error=f"{type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
