from pathlib import Path

def install():
 import viser.infra
 root=Path('/task/web/viser-client')
 if not (root/'index.html').exists():return
 original=viser.infra.WebsockServer.__init__
 def initialize(self,*args,**kwargs):
  kwargs['http_server_root']=root
  original(self,*args,**kwargs)
 viser.infra.WebsockServer.__init__=initialize
