def hub_download(repo_id: str, filename: str, **kwargs) -> str:
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id, filename, **kwargs)
    except Exception:
        from modelscope.hub.file_download import model_file_download
        return model_file_download(model_id=repo_id, file_path=filename)


def from_pretrained(load_fn, model_name: str, **kwargs):
    try:
        return load_fn(model_name, **kwargs)
    except Exception:
        from modelscope import snapshot_download
        return load_fn(snapshot_download(model_name), **kwargs)
