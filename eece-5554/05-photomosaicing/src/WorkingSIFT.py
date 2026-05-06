import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.ndimage import maximum_filter, generate_binary_structure
from utils import *  # Import utilities from utils.py

def harris(I, N=1000, **kwargs):
    param = {
        'disp': False,
        'N': N,
        'thresh': 0,
        'hsize': 3,
        'sigma': 0.5,
        'eig': False,
        'tile': [1, 1],
        'mask': None,
        'fft': False,
    }
    param.update(kwargs)

    I = I.astype(np.float64)
    nr, nc = I.shape

    dx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=np.float64) / 3
    dy = dx.T

    Ix = signal.convolve2d(I, dx, boundary='symm', mode='same')
    Iy = signal.convolve2d(I, dy, boundary='symm', mode='same')

    IxIx = Ix * Ix
    IyIy = Iy * Iy
    IxIy = Ix * Iy

    hsize = param['hsize']
    sigma = param['sigma']
    gmask = gaussian_kernel(hsize, sigma)

    if not param['fft']:
        IxIx = signal.convolve2d(IxIx, gmask, boundary='symm', mode='same')
        IyIy = signal.convolve2d(IyIy, gmask, boundary='symm', mode='same')
        IxIy = signal.convolve2d(IxIy, gmask, boundary='symm', mode='same')
    else:
        m = IxIx.shape[0] + gmask.shape[0] - 1
        n = IxIx.shape[1] + gmask.shape[1] - 1
        G = np.fft.fft2(gmask, s=(m, n))
        IxIx = np.real(np.fft.ifft2(np.fft.fft2(IxIx, s=(m, n)) * G))
        IyIy = np.real(np.fft.ifft2(np.fft.fft2(IyIy, s=(m, n)) * G))
        IxIy = np.real(np.fft.ifft2(np.fft.fft2(IxIy, s=(m, n)) * G))
        w = (hsize - 1) // 2
        IxIx = IxIx[w:w + nr, w:w + nc]
        IyIy = IyIy[w:w + nr, w:w + nc]
        IxIy = IxIy[w:w + nr, w:w + nc]

    B = IxIx + IyIy
    determinant = B*2 - 4 * (IxIx * IyIy - IxIy*2)
    sqrt_term = np.sqrt(np.maximum(determinant, 0)) 
    lambda1 = (B + sqrt_term) / 2
    lambda2 = (B - sqrt_term) / 2

    if param['eig']:
        R = np.minimum(lambda1, lambda2)
    else:
        R = lambda1 * lambda2 - 0.04 * (lambda1 + lambda2)**2

    if param['mask'] is not None:
        mask = param['mask']
        if mask.shape != R.shape:
            raise ValueError("Mask must be the same size as the image.")
    else:
        mask = np.ones_like(R, dtype=bool)

    neighborhood = generate_binary_structure(2, 2)
    local_max = (R == maximum_filter(R, footprint=neighborhood))
    Maxima = (local_max & mask)
    Maxima_R = Maxima * R

    indices = np.argwhere(Maxima_R > param['thresh'])
    m_values = Maxima_R[indices[:, 0], indices[:, 1]]
    sorted_indices = np.argsort(m_values)[::-1]
    i = indices[sorted_indices, 0]
    j = indices[sorted_indices, 1]
    m = m_values[sorted_indices]

    tile = param['tile']
    if tile[0] > 1 and tile[1] > 1:
        ii, jj, mm = [], [], []
        Npts_per_region = int(round(param['N'] / (tile[0] * tile[1])))
        xx = np.round(np.linspace(0, nc, tile[1] + 1)).astype(int)
        yy = np.round(np.linspace(0, nr, tile[0] + 1)).astype(int)
        for pp in range(1, len(xx)):
            idx = np.where((j >= xx[pp - 1]) & (j < xx[pp]))[0]
            for qq in range(1, len(yy)):
                idy = np.where((i >= yy[qq - 1]) & (i < yy[qq]))[0]
                ind = np.intersect1d(idx, idy)
                ind = ind[:min(len(ind), Npts_per_region)]
                ii.extend(i[ind])
                jj.extend(j[ind])
                mm.extend(m[ind])
        ii, jj, mm = np.array(ii), np.array(jj), np.array(mm)
    else:
        ii, jj, mm = i[:param['N']], j[:param['N']], m[:param['N']]

    if param['disp']:
        plt.figure()
        plt.imshow(I, cmap='gray')
        plt.plot(jj, ii, 'y+')
        plt.title('Harris Corners')
        plt.show()

    return ii, jj, mm

def gaussian_kernel(size, sigma):
    size = int(size)
    x, y = np.mgrid[-(size // 2):(size // 2) + 1, -(size // 2):(size // 2) + 1]
    g = np.exp(-(x*2 + y2) / (2 * sigma*2))
    return g / g.sum()

# Load Images
#path = "mural_images"
path = "C:\\Users\\mayan\\Desktop\\ImageStitching\\data1"

images = load_images(path)
print(f"Loaded {len(images)} images.")

def detect_and_compute_keypoints(img):
    try:
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray_img = cv2.equalizeHist(gray_img)
        
        # Detect Harris keypoints
        keypoints_y, keypoints_x, _ = harris(gray_img, N=1000, disp=True, thresh = 0.7)
        if len(keypoints_x) == 0 or len(keypoints_y) == 0:
            print("No keypoints detected.")
            return [], None
        
        keypoints = [cv2.KeyPoint(float(x), float(y), 1) for x, y in zip(keypoints_x, keypoints_y)]
        
        # Check for xfeatures2d compatibility or fallback to ORB
        try:
            brief = cv2.xfeatures2d.BriefDescriptorExtractor_create()
        except AttributeError:
            print("BRIEF not found; falling back to ORB descriptor.")
            brief = cv2.ORB_create()
        
        img_uint8 = np.uint8(img)
        keypoints, descriptors = brief.compute(img_uint8, keypoints)
        if descriptors is None:
            print("Descriptors could not be computed.")
            return keypoints, None

        print("Descriptors shape:", descriptors.shape)
        return keypoints, descriptors
    except Exception as e:
        print(f"Error in keypoint detection and descriptor computation: {e}")
        return [], None


def stitch_images(img1, img2, kp1, kp2, matches):
    img1_pts, img2_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2), np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(img1_pts, img2_pts, cv2.RANSAC, 5.0)
    
    img1_warped, img2_padded = warpPerspectivePadded(img1, img2, H)
    stitched_image = masking(img1_warped, img2_padded, 0.5)
    return np.uint8(stitched_image)

def create_panorama(images):
    stitched_image = images[0]
    for i in range(1, len(images)):
        print(f"Stitching image {i-1} and {i}...")
        keypoints1, descriptors1 = detect_and_compute_keypoints(stitched_image)
        keypoints2, descriptors2 = detect_and_compute_keypoints(images[i])

        #bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = match_features(descriptors1, descriptors2)
        #matches = sorted(matches, key=lambda x: x.distance)
        print(f"Number of good matches between stitched image and image {i}: {len(matches)}")

        draw_matches(stitched_image, images[i], keypoints1, keypoints2, matches, num_matches=30)
        stitched_image = stitch_images(stitched_image, images[i], keypoints1, keypoints2, matches)
    
    return stitched_image

# Create and Display Panorama
panorama = create_panorama(images)
plt.figure(figsize=(15, 10))
#plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
plt.imshow(panorama)
plt.title("Panorama Image")
plt.axis("off")
plt.show()