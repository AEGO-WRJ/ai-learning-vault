import os
import urllib.request
from urllib.parse import urlsplit
import httpx

LOOPBACK = "127.0.0.1,localhost"


def detected_proxy():
    found = urllib.request.getproxies()
    return found.get("https") or found.get("http") or found.get("all")


def validate_proxy(raw):
    try:
        url = urlsplit(raw or "")
        return url.scheme in {"http", "https"} and bool(url.hostname) and url.port != 0
    except ValueError:
        return False


def proxy_environment(settings):
    env = {
        k: v
        for k, v in os.environ.items()
        if k.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    }
    mode = settings.get("proxy_mode", "system")
    proxies = urllib.request.getproxies() if mode == "system" else {}
    for scheme in ("http", "https"):
        url = (
            settings.get("proxy_url")
            if mode == "custom"
            else proxies.get(scheme) or proxies.get("all")
        )
        if url:
            env[scheme.upper() + "_PROXY"] = url
    env["NO_PROXY"] = LOOPBACK
    return env


def http_client(settings):
    env = proxy_environment(settings)
    mounts = {
        scheme + "://": httpx.HTTPTransport(
            proxy=env[scheme.upper() + "_PROXY"], trust_env=False
        )
        for scheme in ("http", "https")
        if scheme.upper() + "_PROXY" in env
    }
    for host in env["NO_PROXY"].split(","):
        mounts["all://" + host] = None
    return httpx.Client(mounts=mounts, trust_env=False, timeout=25)
