import numpy as np
import data
from data import MHpaints, S, V_lambda, xbar,ybar,zbar, M

#Constants
dl = 10

#Gamma Encoding
def gamma_encode(u):
    u = np.clip(u, 0, None)   # clip negative values
    a = 0.055
    return np.where(u <= 0.0031308,
                    12.92 * u,
                    (1+a) * np.power(u, 1/2.4) - a)

def computeXYZ(R):
  X = np.sum(R * S * xbar) * dl
  Y = np.sum(R * S * ybar) * dl
  Z = np.sum(R * S * zbar) * dl

  # compute k locally (normalizes a perfect diffuser to Y=100)
  k_local = 100.0 / (np.sum(S * ybar) * dl)

  XYZ = (k_local * np.array([X, Y, Z])) / 100.0
  return XYZ

#Convert Spectral data ro sRGB via XYZ
def spectralToRGB(R, M):
  rgb_lin = M @ computeXYZ(R)

  rgb = gamma_encode(rgb_lin)
  rgb = np.clip(rgb, 0, 1)   # safe
  return rgb

# Kubelka Munk
def KSRatio(R):
  if R.max() > 1.001:          # handle 0..100 input
      R = R / 100.0
  R = np.clip(R, 1e-6, 0.999999)#safe
  return (((1-R)**2)/(2*R))

#Use the KM mixing equation to mix samples
def mix_reflect_toRGB(mix, M):
  mix_reflectance = (1+mix) - np.sqrt(np.maximum((1+mix)**2 - 1,0.0))
  rgb_lin = M @ computeXYZ(mix_reflectance)
  rgb = gamma_encode(rgb_lin)
  rgb = np.clip(rgb, 0, 1)   # safe
  return rgb



#Find luminance of paint
def findLuminance(paintToFind):
  numer = np.sum(paintToFind * S * V_lambda)*dl
  denom = np.sum(S * V_lambda) *dl

  return (numer/denom)**0.5

def findTintStrength(paintToFind):
  KS = KSRatio(paintToFind)
  KS_val = np.sum(KS * V_lambda) / np.sum(V_lambda)

  KSref = KSRatio(MHpaints["magenta"])
  KSref_val = np.sum(KSref * V_lambda) / np.sum(V_lambda)


  return (KS_val/KSref_val)**0.2