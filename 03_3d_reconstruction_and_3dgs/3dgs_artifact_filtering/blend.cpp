/**
 * @file blend.cpp
 * @brief C++17 高斯溅射（2D 投影椭球）Alpha-Blending 软渲染核。
 *
 * 用于快速生成 3DGS 伪影筛选前后的四列同视角对比渲染图（原图 / 删除 / 定向压缩 / 疑似高亮）。
 * 输入（stdin）：Header(width, height, count) + 已按深度排序的 Splat 数组（含 2D 逆协方差 ia, ib, ic）；
 * 渲染规则：在 3σ 截断范围（马氏距离平方 <= 9.0）内执行前向透射率累加（t *= 1 - alpha），
 *          同时累计疑似伪影基元的加权贡献 p.selected。
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Splat {
  float x,y, ia,ib,ic, rx,ry, red,green,blue,alpha, suspect;
};
struct Pixel {
  float r=0, g=0, b=0, t=1, selected=0;
};
struct Header {int width,height,count;};
int main() {
  Header hdr;
  if (fread(&hdr,sizeof(hdr),1,stdin)!=1) return 1;
  std::vector<Splat> splats(hdr.count);
  if(fread(splats.data(),sizeof(Splat),splats.size(),stdin)!=splats.size()) return 2;
  std::vector<Pixel> pixels(hdr.width*hdr.height);
  for (const Splat &s:splats) {
    const int xmin=std::max(0,(int)std::ceil(s.x-s.rx)), xmax=std::min(hdr.width-1,(int)std::floor(s.x+s.rx));
    const int ymin=std::max(0,(int)std::ceil(s.y-s.ry)), ymax=std::min(hdr.height-1,(int)std::floor(s.y+s.ry));
    for(int y=ymin;y<=ymax;++y){
      float dy=y-s.y;
      for(int x=xmin;x<=xmax;++x){
        Pixel &p=pixels[y*hdr.width+x];
        if(p.t<0.0001f) continue;
        float dx=x-s.x;
        float distance=s.ia*dx*dx+2*s.ib*dx*dy+s.ic*dy*dy;
        if(distance>9.0f) continue;
        float alpha=std::min(.99f,s.alpha*std::exp(-.5f*distance));
        if(alpha<1.f/255.f) continue;
        float w=p.t*alpha;
        p.r+=w*s.red;
        p.g+=w*s.green;
        p.b+=w*s.blue;
        p.selected+=w*s.suspect;
        p.t*=1-alpha;
      }
    }
  }
  return fwrite(pixels.data(),sizeof(Pixel),pixels.size(),stdout)==pixels.size()?0:3;
}
