"""Safe fetching for GET /api/proxy-image (server_extras.py).

The proxy exists so a browser can draw a remote garment image on a canvas without CORS taint
(testers/test_tailor.html and the stylist app). It used to fetch any URL it was given, which let
anyone make this server call its own internal addresses, the EC2 metadata service or anything else
on the private network, and hand back the answer.

What this module allows:
- http and https only, on the default ports (80 and 443), with no user name or password in the URL.
- Hosts that resolve only to public internet addresses. Loopback, private, link-local (including
  169.254.169.254, the cloud metadata service), carrier-grade NAT, multicast, reserved and other
  special-use ranges are refused, for IPv4 and IPv6 (IPv4-mapped IPv6 included).
- The check runs on the address the socket actually connects to, so a DNS answer that changes between
  the check and the connection (DNS rebinding) can't slip through.
- Every redirect hop is checked the same way, up to MAX_REDIRECTS hops.
- The answer has to be an image (image/*, not SVG, which can carry script) of at most MAX_BYTES.
- Environment proxy settings are ignored, so the check always applies to the real destination.
"""
import http.client
import ipaddress
import socket
import ssl
from urllib.parse import urljoin, urlsplit

MAX_BYTES = 10 * 1024 * 1024
MAX_REDIRECTS = 3
TIMEOUT_SECONDS = 15
ALLOWED_PORTS = {"http": 80, "https": 443}
_REDIRECT_CODES = {301, 302, 303, 307, 308}
_BLOCKED_IMAGE_TYPES = {"image/svg+xml"}
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class ImageProxyError(Exception):
    """A fetch the proxy refused or couldn't complete. status is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def ip_allowed(ip: str) -> bool:
    """True only for a public internet address."""
    try:
        addr = ipaddress.ip_address(ip.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address):
        mapped = addr.ipv4_mapped or addr.sixtofour
        if mapped is not None:
            return ip_allowed(str(mapped))
        if addr.teredo is not None:
            return False
        if addr in _NAT64:
            return ip_allowed(str(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)))
    if addr.is_multicast or addr.is_unspecified or addr.is_loopback or addr.is_link_local:
        return False
    if addr.is_private or addr.is_reserved:
        return False
    return addr.is_global


def check_url(url: str) -> tuple:
    """Parse a URL and refuse anything but a plain http(s) address on a default port.

    Returns (scheme, host, port, path_with_query)."""
    if not isinstance(url, str) or not url.strip():
        raise ImageProxyError("An image URL is required.")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise ImageProxyError("That image URL isn't valid.")
    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_PORTS:
        raise ImageProxyError("Only http and https image URLs can be proxied.")
    if parts.username is not None or parts.password is not None:
        raise ImageProxyError("Image URLs with a user name or password can't be proxied.")
    host = parts.hostname
    if not host:
        raise ImageProxyError("That image URL has no host.")
    default_port = ALLOWED_PORTS[scheme]
    if port is not None and port != default_port:
        raise ImageProxyError("Image URLs on a non-standard port can't be proxied.")
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    return scheme, host, default_port, path


def _safe_create_connection(address, timeout=None, source_address=None, *args, **kwargs):
    """socket.create_connection, but only to public addresses.

    Resolves the host itself and connects to an address it has just checked, so the address that is
    checked is the one that is used. Every address the host resolves to has to be public: a host that
    answers with a mix of public and private addresses is refused."""
    host, port = address
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise ImageProxyError("The image host couldn't be found.", status=502)
    if not infos:
        raise ImageProxyError("The image host couldn't be found.", status=502)
    for info in infos:
        if not ip_allowed(info[4][0]):
            raise ImageProxyError("That image host points to a private or internal address.")
    last_error = None
    for family, socktype, proto, _canon, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            if timeout is not None:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as e:
            last_error = e
            sock.close()
    raise ImageProxyError("Couldn't connect to the image host.", status=502) from last_error


def _open(scheme: str, host: str, port: int, path: str, timeout: float):
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout,
                                           context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn._create_connection = _safe_create_connection
    conn.request("GET", path, headers={
        "User-Agent": "Mozilla/5.0 (compatible; ChatWonderImageProxy/1.0)",
        "Accept": "image/*",
    })
    return conn, conn.getresponse()


def fetch_image(url: str, *, max_bytes: int = MAX_BYTES, timeout: float = TIMEOUT_SECONDS) -> tuple:
    """Fetch a public image. Returns (bytes, content_type); raises ImageProxyError."""
    current = url
    for _hop in range(MAX_REDIRECTS + 1):
        scheme, host, port, path = check_url(current)
        conn = None
        try:
            conn, resp = _open(scheme, host, port, path, timeout)
            if resp.status in _REDIRECT_CODES:
                location = resp.getheader("Location")
                if not location:
                    raise ImageProxyError("The image host sent a redirect with no address.", status=502)
                current = urljoin(current, location)
                continue
            if resp.status != 200:
                raise ImageProxyError(f"The image host answered {resp.status}.", status=502)
            content_type = (resp.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
            if not content_type.startswith("image/") or content_type in _BLOCKED_IMAGE_TYPES:
                raise ImageProxyError("That URL isn't an image the proxy can return.", status=415)
            length = resp.getheader("Content-Length")
            if length and length.strip().isdigit() and int(length) > max_bytes:
                raise ImageProxyError("That image is too large to proxy.", status=413)
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ImageProxyError("That image is too large to proxy.", status=413)
            return data, content_type
        except ImageProxyError:
            raise
        except (OSError, http.client.HTTPException, ssl.SSLError):
            raise ImageProxyError("Could not fetch the image.", status=502)
        finally:
            if conn is not None:
                conn.close()
    raise ImageProxyError("The image host redirected too many times.", status=502)
