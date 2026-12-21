import pytest

from liconn_err import config
from liconn_err.links import fileglancer_url


def test_config_file_lookup(tmp_path, monkeypatch):
    monkeypatch.delenv(config.CONFIG_ENV)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.chdir(tmp_path)
    assert config.config_path() is None and config.load_config() == {}
    user = tmp_path / "xdg" / "liconn-err" / "config.toml"
    user.parent.mkdir(parents=True)
    user.write_text('root = "/user/root"\n')
    assert config.configured_root().as_posix() == "/user/root"
    (tmp_path / config.LOCAL_NAME).write_text('root = "/local/root"\n')
    assert config.configured_root().as_posix() == "/local/root", "a file in the working directory comes first"
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path / "missing.toml"))
    with pytest.raises(FileNotFoundError):
        config.load_config()


def test_config_data_links_and_environment_order(tmp_path, monkeypatch):
    path = tmp_path / "c.toml"
    path.write_text('[data_links]\n"/data/lab/me/" = "cfg"\n"/data/other" = "cfg2"\n')
    monkeypatch.setenv(config.CONFIG_ENV, str(path))
    assert fileglancer_url("/data/lab/me/a.json").endswith("/files/cfg/data/lab/me/a.json")
    monkeypatch.setenv("LICONN_ERR_DATA_LINKS", "/data/other=env")
    assert "/files/env/" in fileglancer_url("/data/other/x"), "the environment overrides the file"
    assert "/files/cfg/" in fileglancer_url("/data/lab/me/b"), "and keeps the file's other links"
