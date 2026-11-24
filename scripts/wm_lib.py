"""Shared code for the faint "(c) 2026 Google" marks inside the photos. They are drawn in the panorama's own frame (text along
the horizon circles, constant angular size), so the four views of a location are first unwrapped to an equirectangular strip
(azimuth -45..315 degrees from north x elevation EL_TOP..EL_BOT, PPD pixels per degree) in which every mark has the same shape."""
import os, sys, numpy as np, torch, torch.nn.functional as F
from torchvision.io import decode_jpeg, ImageReadMode
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
import geo_features as gf
PPD, EL_TOP, EL_BOT = 8, 40, -36; A, H, FW = 360 * PPD, (EL_TOP - EL_BOT) * PPD, 90 * PPD
_d = torch.deg2rad((torch.arange(FW) + 0.5) / PPD - 45); _e = torch.deg2rad(EL_TOP - (torch.arange(H) + 0.5) / PPD)
_x = 319.5 + 320 * torch.tan(_d)[None].expand(H, -1); _y = 319.5 - 320 * torch.tan(_e)[:, None] / torch.cos(_d)[None]
GRID = torch.stack([(_x + 0.5) / 640 * 2 - 1, (_y + 0.5) / 640 * 2 - 1], -1)                       # [H, FW, 2] for one view
VALID = ((_y > 2) & (_y < 606)).float()                                                           # inside the photo, above the logo line
def load(p):
    x = decode_jpeg(gf._read(p), mode=ImageReadMode.GRAY)[0].float()
    return x if tuple(x.shape) == (640, 640) else F.interpolate(x[None, None], size=(640, 640), mode="bilinear", antialias=True)[0, 0]
def strip(views):
    '''views [B, 4, 640, 640] (north, east, south, west) -> (equirectangular strips [B, 1, H, A], valid mask [1, 1, H, A])'''
    B = views.shape[0]; s = F.grid_sample(views.reshape(B * 4, 1, 640, 640), GRID[None].expand(B * 4, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False)
    return s.reshape(B, 4, H, FW).permute(0, 2, 1, 3).reshape(B, 1, H, A), VALID.repeat(1, 4)[None, None]
def cpad(x, ph, pw): return F.pad(F.pad(x, (pw, pw, 0, 0), mode="circular"), (0, 0, ph, ph), mode="replicate")      # azimuth wraps around
def box(e, kh, kw): return F.avg_pool2d(F.avg_pool2d(cpad(e, kh // 2, kw // 2), (1, kw), stride=1), (kh, 1), stride=1)
def highpass(g): return g - F.avg_pool2d(cpad(g, 0, 2), (1, 5), stride=1)                          # thin vertical strokes
def az_el(x, y): return (x + 0.5) / PPD - 45, EL_TOP - (y + 0.5) / PPD                             # strip pixel -> degrees
