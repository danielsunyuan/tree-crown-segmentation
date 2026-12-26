import bisect
import math
import numpy as np


class Grid:
    """Balanced native-pixel windows and nearest-centre ownership (row-major ties)."""
    def __init__(self, width, height, tile=1024, stride=512):
        if min(width,height,tile,stride)<=0 or stride>tile:
            raise ValueError('Positive dimensions and 0 < stride <= tile required')
        self.width,self.height,self.tile,self.stride=width,height,tile,stride
        def starts(n):
            return [0] if n<=tile else np.linspace(0,n-tile,math.ceil((n-tile)/stride)+1,dtype=int).tolist()
        self.xs,self.ys=starts(width),starts(height)
        self.xb=[0]+[(a+b)/2+tile/2 for a,b in zip(self.xs,self.xs[1:])]+[width]
        self.yb=[0]+[(a+b)/2+tile/2 for a,b in zip(self.ys,self.ys[1:])]+[height]
    def __len__(self): return len(self.xs)*len(self.ys)
    def window(self,i):
        row,col=divmod(i,len(self.xs)); x,y=self.xs[col],self.ys[row]
        return x,y,min(x+self.tile,self.width),min(y+self.tile,self.height)
    def windows(self):
        for i in range(len(self)): yield self.window(i)
    def cell(self,i):
        row,col=divmod(i,len(self.xs))
        return self.xb[col],self.yb[row],self.xb[col+1],self.yb[row+1]
    def owner(self,x,y):
        if not (0<=x<=self.width and 0<=y<=self.height):
            raise ValueError('Centroid outside raster')
        col=max(0,bisect.bisect_left(self.xb[1:-1],x))
        row=max(0,bisect.bisect_left(self.yb[1:-1],y))
        return row*len(self.xs)+col
