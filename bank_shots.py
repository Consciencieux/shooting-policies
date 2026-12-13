"""Static wall and projectile geometry available in the game's board tensor."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class BankShots(nn.Module):
    trajectory_segments=3
    near_self_limit=190
    def __init__(self, model, strength=1.0):
        super().__init__()
        self.model = model
        self.strength = strength
        vy, vx = torch.meshgrid(torch.arange(9.), torch.arange(12.), indexing="ij")
        hy, hx = torch.meshgrid(torch.arange(10.), torch.arange(11.), indexing="ij")
        self.register_buffer("vertical_x", vx.flatten() * 96)
        self.register_buffer("vertical_y", vy.flatten() * 96)
        self.register_buffer("horizontal_x", hx.flatten() * 96)
        self.register_buffer("horizontal_y", hy.flatten() * 96)
        angle=torch.tensor([-3,0,3,-12,12,-24,24,-36,36,-48,48])*math.pi/180
        self.register_buffer("sin_offsets",angle.sin().unsqueeze(0))
        self.register_buffer("cos_offsets",angle.cos().unsqueeze(0))
        self.register_buffer("aim_steps",torch.tensor([0.,0.,0.,1.,1.,2.,2.,3.,3.,4.,4.]))
        self.register_buffer("aim_sign",torch.tensor([-1,0,1,-1,1,-1,1,-1,1,-1,1]))

    def wall_distance(self, x, y, dx, dy, vertical, horizontal, margin=8.):
        nx=dx.unsqueeze(-1)
        ny=dy.unsqueeze(-1)
        tx=(self.vertical_x-margin*torch.sign(nx)-x.unsqueeze(-1))/torch.where(nx.abs()>1e-5,nx,1.)
        ty=(self.horizontal_y-margin*torch.sign(ny)-y.unsqueeze(-1))/torch.where(ny.abs()>1e-5,ny,1.)
        along_y=y.unsqueeze(-1)+tx*ny-self.vertical_y
        along_x=x.unsqueeze(-1)+ty*nx-self.horizontal_x
        v=(nx.abs()>1e-5)&(tx>.001)&(along_y>=1-margin)&(along_y<=95+margin)&vertical
        h=(ny.abs()>1e-5)&(ty>.001)&(along_x>=1-margin)&(along_x<=95+margin)&horizontal
        tx=torch.where(v,tx,10000.).amin(dim=-1)
        ty=torch.where(h,ty,10000.).amin(dim=-1)
        vertical_first=tx<ty
        return torch.minimum(tx,ty),vertical_first

    @staticmethod
    def contact(x,y,dx,dy,cx,cy,max_distance):
        ex,ey=cx-x,cy-y
        projection=ex*dx+ey*dy
        offset=ex*dy-ey*dx
        radius=24.5
        intersect=projection-(radius*radius-offset.square()).clamp_min(0).sqrt()
        valid=(projection>0)&(offset.abs()<radius)&(intersect<max_distance)
        return torch.where(valid,intersect.clamp_min(0),10000.)

    @staticmethod
    def maze_walls(board):
        field=board[:,204:].reshape(-1,5,9,11)
        valid=field[:,0]>0
        left=F.pad(field[:,3]>0,(0,1))
        up=F.pad(field[:,4]>0,(0,0,0,1))
        vertical=((F.pad(valid,(0,1))|F.pad(valid,(1,0)))&~left).flatten(1).unsqueeze(1)
        horizontal=((F.pad(valid,(0,0,0,1))|F.pad(valid,(0,0,1,0)))&~up).flatten(1).unsqueeze(1)
        return vertical,horizontal

    def geometry(self, board):
        global_angle=board[:,39:40]*(2*math.pi)
        cos,sin=global_angle.cos(),global_angle.sin()
        start_x=board[:,37:38]*(11*96)
        start_y=board[:,38:39]*(9*96)
        local_x=board[:,40:41]*1152
        local_y=board[:,41:42]*1152
        target_x=start_x+cos*local_x-sin*local_y
        target_y=start_y+sin*local_x+cos*local_y
        vertical,horizontal=self.maze_walls(board)
        dx=cos*self.cos_offsets-sin*self.sin_offsets
        dy=sin*self.cos_offsets+cos*self.sin_offsets
        x,y=start_x,start_y
        total=torch.zeros_like(dx)
        best=torch.full_like(dx,10000.)
        own=torch.full_like(dx,10000.)
        for i in range(self.trajectory_segments):
            distance,vertical_hit=self.wall_distance(x,y,dx,dy,vertical,horizontal)
            if i==0:
                allowed=distance>27
            target=self.contact(x,y,dx,dy,target_x,target_y,distance)
            best=torch.minimum(best,torch.where(target<9999,target+total,10000.))
            if i>0:
                risk=self.contact(x,y,dx,dy,start_x,start_y,distance)
                own=torch.minimum(own,torch.where(risk<9999,risk+total,10000.))
            if i==self.trajectory_segments-1:
                break
            distance=distance.clamp_max(1200)
            total=total+distance
            x=x+dx*(distance-.08)
            y=y+dy*(distance-.08)
            dx=torch.where(vertical_hit,-dx,dx)
            dy=torch.where(vertical_hit,dy,-dy)
        return allowed,best,own

    def adjustment(self, board):
        allowed,hit,own=self.geometry(board)
        available=(board[:,1:2]<.13)&(board[:,2:3]<1)
        burst=board[:,7:8]>.5
        danger=(board[:,30:31]>0)&(board[:,33:34]<.79)
        near_target=(board[:,12:13]<.52)&(board[:,17:18]>0)
        safe=allowed&(hit<650)&(hit+4<own)&near_target
        ready=safe[:,:3]&available&~danger&~burst
        bad_now=(~allowed[:,:3]|((own[:,:3]<self.near_self_limit)&(own[:,:3]<hit[:,:3])))&~burst
        firing=self.strength*(ready.float()*12-bad_now.float()*5).unsqueeze(1)
        risk=(hit*.007+self.aim_steps*.7)
        choice=torch.where(safe,risk,1000.).argmin(1,keepdim=True)
        turn=self.aim_sign[choice]
        adjust=(choice>=3)&safe.any(1,keepdim=True)&~danger&~burst
        aim=(turn==self.aim_sign[:3]).float()*adjust.float()*self.strength*5.0
        brake=torch.tensor([0.,1.,0.],device=board.device).reshape(1,3,1)
        hold=adjust.float().unsqueeze(2)*brake*self.strength*2.5
        movement=aim.unsqueeze(1)+hold
        output=torch.stack((movement,firing+movement),dim=3)
        return output.reshape(-1,18)

    def forward(self, board):
        return self.model(board)+self.adjustment(board)

    # PPO must use the same adjusted distribution as the exported sampler.
    def features(self, board):
        return torch.cat((self.model.features(board), self.adjustment(board)), dim=1)

    def logits(self, features):
        hidden, scores = features.split((self.model.actor.in_features, self.model.actor.out_features), dim=1)
        return self.model.logits(hidden) + scores

    def value(self, features):
        return self.model.value(features[:, :self.model.actor.in_features])
