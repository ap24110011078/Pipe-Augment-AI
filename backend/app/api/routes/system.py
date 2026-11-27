import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional
from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings

router = APIRouter(prefix="/system", tags=["system-information"])

AI_RUNTIME_MODULES = (
    "torch",
    "torchvision",
    "cv2",
    "diffusers",
    "transformers",
    "accelerate",
    "lpips",
    "skimage",
)


def query_gpu_info() -> Dict[str, Any]:
    """Queries GPU telemetry via nvidia-smi with graceful fallback if unavailable."""
    if not shutil.which("nvidia-smi"):
        return {
            "gpu_detected": False,
            "error": "nvidia-smi binary not in system PATH",
        }

    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().split(",")]
            if len(parts) >= 4:
                return {
                    "gpu_detected": True,
                    "model_name": parts[0],
                    "total_memory_mb": int(parts[1]),
                    "free_memory_mb": int(parts[2]),
                    "driver_version": parts[3],
                }
    except Exception as exc:
        return {
            "gpu_detected": False,
            "error": str(exc),
        }

    return {
        "gpu_detected": False,
        "error": "No GPU devices reported by nvidia-smi",
    }


def check_ai_environment(python_path: Path) -> Dict[str, Any]:
    if not python_path.is_file():
        return {
            "environment_ready": False,
            "missing_dependencies": ["AI Python environment"],
            "check_error": None,
        }

    check_script = (
        "import importlib.util, json; "
        f"modules = {AI_RUNTIME_MODULES!r}; "
        "print(json.dumps([name for name in modules if importlib.util.find_spec(name) is None]))"
    )
    try:
        result = subprocess.run(
            [str(python_path), "-c", check_script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "environment_ready": False,
            "missing_dependencies": [],
            "check_error": "AI environment check timed out.",
        }
    except OSError as exc:
        return {
            "environment_ready": False,
            "missing_dependencies": [],
            "check_error": f"Could not run AI Python executable: {exc}",
        }

    if result.returncode != 0:
        return {
            "environment_ready": False,
            "missing_dependencies": [],
            "check_error": result.stderr.strip() or "AI environment check failed.",
        }

    missing_dependencies = json.loads(result.stdout)
    return {
        "environment_ready": not missing_dependencies,
        "missing_dependencies": missing_dependencies,
        "check_error": None,
    }


@router.get(
    "/info",
    summary="Get real system environment, hardware telemetry, and augmentation capabilities",
)
def get_system_info(settings: Settings = Depends(get_settings)):
    """Returns genuine hardware status, AI worker status, and capability descriptors."""
    gpu_telemetry = query_gpu_info()
    ai_environment = check_ai_environment(settings.AI_PYTHON_PATH)

    return {
        "app_name": settings.APP_NAME,
        "app_version": settings.APP_VERSION,
        "hardware": {
            "gpu": gpu_telemetry,
        },
        "ai_worker": {
            **ai_environment,
            "python_executable": str(settings.AI_PYTHON_PATH),
            "setup_command": ".\\setup-ai.ps1",
        },
        "capabilities": {
            "augmentation_methods": ["traditional", "generative"],
            "traditional_transforms": [
                "brightness",
                "contrast",
                "gamma",
                "uneven_illumination",
                "soft_shadow",
                "gaussian_blur",
                "gaussian_noise",
                "jpeg_compression",
                "downsample_restore",
            ],
            "generative_conditions": [
                "low_light_inspection",
                "directional_industrial_lighting",
                "bright_daylight",
                "harsh_shadows",
                "wet_surface",
                "dusty_surface",
            ],
            "frozen_controlnet_config": {
                "base_model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
                "controlnet_model": "lllyasviel/control_v11p_sd15_canny",
                "control_scale": 0.80,
                "strength": 0.35,
                "guidance_scale": 5.0,
                "num_inference_steps": 30,
                "canny_thresholds": [100, 200],
            },
        },
        "upload_limits": {
            "max_upload_bytes": settings.MAX_UPLOAD_BYTES,
            "max_upload_mb": settings.MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_image_pixels": settings.MAX_IMAGE_PIXELS,
            "supported_formats": ["JPEG", "PNG", "WEBP"],
        },
    }
