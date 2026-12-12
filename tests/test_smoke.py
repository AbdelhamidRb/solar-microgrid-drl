from importlib import import_module


def test_src_is_importable():
    assert import_module("src").__name__ == "src"
