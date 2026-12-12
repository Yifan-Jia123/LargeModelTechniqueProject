import os
import ssl


def patch_windows_ssl_store():
    if os.name != "nt":
        return
    if os.environ.get("TRAVELPLANNER_DISABLE_SSL_PATCH") == "1":
        return
    ssl.SSLContext.load_default_certs = lambda self, purpose=ssl.Purpose.SERVER_AUTH: None
