# /opt/apps/ComfyUI/ops/prevent_dit_bounce.py
import logging
import comfy.model_management as mm

logger = logging.getLogger("dit_bounce_guard")


def prepare_sampler_vram_no_bounce(model_patcher, device):
    """
    Substitui o antigo free_memory(11.0 * 1024**3, dev, keep_loaded=[model]).
    Mantem o DiT 100% intacto se um clone equivalente ja estiver na VRAM
    e descarrega APENAS modelos estranhos (VideoVAE / AudioVAE / TextEncoder).
    """
    keep_lms = []
    for i in range(len(mm.current_loaded_models) - 1, -1, -1):
        lm = mm.current_loaded_models[i]
        if lm.device != device or lm.model is None:
            continue
        if lm.model is model_patcher or (hasattr(model_patcher, "is_clone") and model_patcher.is_clone(lm.model)):
            keep_lms.append(lm)
        else:
            # Descarrega imediatamente VideoVAE/AudioVAE residuais sem tocar no DiT
            if lm.model_unload():
                mm.current_loaded_models.pop(i)

    if not keep_lms:
        mm.free_memory(int(11.0 * (1024 ** 3)), device)
    else:
        mm.soft_empty_cache()


def install_clone_reuse_guard() -> bool:
    orig_load = mm.load_models_gpu
    if getattr(orig_load, "_bounce_guarded", False):
        return True

    def _guarded_load_models_gpu(models, *args, **kwargs):
        for x in models:
            for lm in mm.current_loaded_models:
                if (
                    lm.model is not None
                    and lm.model is not x
                    and lm.device == x.load_device
                    and hasattr(x, "is_clone")
                    and x.is_clone(lm.model)
                    and x.clone_has_same_weights(lm.model)
                ):
                    # Reaponta o LoadedModel residente (total ou parcial) para o novo clone do CFGGuider!
                    lm._set_model(x)
                    break
        return orig_load(models, *args, **kwargs)

    _guarded_load_models_gpu._bounce_guarded = True
    mm.load_models_gpu = _guarded_load_models_gpu
    logger.info("Guard contra bounce de clones CFGGuider instalado em load_models_gpu!")
    return True
