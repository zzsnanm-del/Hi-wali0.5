"""Address policy shared by the door launchers, Web front end and model service."""
import errno
import http.client
import io
import json
import selectors
import ssl
import threading
import time
from ipaddress import IPv4Address
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'door_net.json').read_text())
ROUTES = ('campus','tailscale')
NAMES = ('校园网','Tailscale')
def addresses(role):
    hosts = tuple(str(IPv4Address(CONFIG[r][role])) for r in ROUTES)
    if len(set(hosts)) != len(hosts) or any(IPv4Address(h).is_unspecified or IPv4Address(h).is_multicast for h in hosts):
        raise ValueError('请检查 door_net.json 中的地址。')
    return hosts
ROBOTS = addresses('robot')
SERVERS = addresses('server')
ENDPOINTS = tuple('https://%s:8768' % h for h in SERVERS)

def client_context():
    return ssl.create_default_context(cafile=str(ROOT/'door_server.crt'))

def server_context():
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(ROOT/'door_server.crt'), str(ROOT/'.door_server.key'))
    return ctx

class Listener:
    """Serve only named interfaces. Missing addresses are retried while the other link is active."""
    def __init__(self, factory, hosts, port, handler, tls=None):
        self.factory,self.hosts,self.port,self.handler,self.tls=factory,hosts,port,handler,tls
        self.bound={}
        self.sel=selectors.DefaultSelector()
        self.setup=None

    def bind(self):
        for h in self.hosts:
            if h in self.bound:
                continue
            try:
                server=self.factory((h,self.port),self.handler)
            except OSError as exc:
                if exc.errno==errno.EADDRNOTAVAIL:
                    continue
                raise
            try:
                if self.tls:
                    server.socket=self.tls.wrap_socket(server.socket,server_side=True,do_handshake_on_connect=False)
                if self.setup:
                    self.setup(server)
                self.sel.register(server,selectors.EVENT_READ)
                self.bound[h]=server
                self.port=server.server_port
                print('监听 %s:%d'%(h,self.port),flush=True)
            except BaseException:
                server.server_close()
                raise
        if not self.bound:
            raise RuntimeError('配置中的地址均未上线，请检查 door_net.json。')

    def __enter__(self):
        try:
            self.bind()
        except BaseException:
            self.__exit__(None,None,None)
            raise
        return self

    def serve(self,setup):
        self.setup=setup
        for srv in self.bound.values():
            setup(srv)
        next_bind=time.monotonic()+4
        while True:
            for key,_ in self.sel.select(.4):
                key.fileobj._handle_request_noblock()
            next(iter(self.bound.values())).service_actions()
            if len(self.bound)!=len(self.hosts) and time.monotonic()>=next_bind:
                next_bind=time.monotonic()+4
                try:
                    self.bind()
                except OSError as exc:
                    print('备用地址暂不可用',exc,flush=True)

    def __exit__(self,*_):
        self.sel.close()
        for srv in self.bound.values():
            srv.server_close()

class Transport:
    """Try the preferred path first. Only network failures can replay an idempotent request."""
    def __init__(self, endpoints=ENDPOINTS):
        self.urls=tuple(endpoints)
        self.context=client_context() if any(u.startswith('https://') for u in self.urls) else None
        self.cooldown=0.
        self.lock=threading.Lock()
        self.active=None

    def info(self):
        with self.lock:
            i=self.active
            return dict(endpoint=self.urls[i] if i is not None else '',
                        route=(NAMES[i] if len(self.urls)==2 else '指定地址') if i is not None else '未连接')

    def send(self,path,headers,data=None,timeout=10):
        with self.lock:
            backup=len(self.urls)==2 and self.cooldown>time.monotonic()
        order=(1,0) if backup else tuple(range(len(self.urls)))
        last=None
        preferred_failed=False
        for i in order:
            u=urlsplit(self.urls[i])
            if hasattr(data,'seek'):
                data.seek(0)
            conn=(http.client.HTTPSConnection(u.hostname,u.port,timeout=1.8,context=self.context)
                  if u.scheme=='https' else http.client.HTTPConnection(u.hostname,u.port,timeout=1.8))
            try:
                conn.connect()
                conn.sock.settimeout(timeout)
                conn.request('GET' if data is None else 'POST',path,body=data,headers=headers)
                response=conn.getresponse()
                raw=response.read()
                if not 200<=response.status<300:
                    raise HTTPError(self.urls[i]+path,response.status,response.reason,response.headers,io.BytesIO(raw))
                result=json.loads(raw)
                with self.lock:
                    if i==0:
                        self.cooldown=0.
                    elif preferred_failed:
                        self.cooldown=time.monotonic()+CONFIG['retry_seconds']
                    if self.active!=i:
                        self.active=i
                        print('server 路径',self.urls[i],flush=True)
                return result
            except HTTPError:
                raise
            except (OSError,http.client.HTTPException) as exc:
                last=exc
                if i==0:
                    preferred_failed=True
            finally:
                conn.close()
        with self.lock:
            self.active=None
            self.cooldown=0.
        raise OSError('两条路径均未连通' if len(order)>1 else '指定地址未连通') from last
