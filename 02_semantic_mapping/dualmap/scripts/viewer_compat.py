"""Use only the workspace's label compatibility frontend, preserving package files."""
from pathlib import Path


def install():
    import viser.infra
    root=Path('/task/private-patches/viser-client/build')
    if not (root/'index.html').exists():
        return
    original=viser.infra.WebsockServer.__init__
    if getattr(original,'dualmap_frontend',False):return
    def initialize(self,*args,**kwargs):
        kwargs['http_server_root']=root
        original(self,*args,**kwargs)
    initialize.dualmap_frontend=True
    viser.infra.WebsockServer.__init__=initialize
