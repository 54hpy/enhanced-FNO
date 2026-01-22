from timeit import default_timer
import matplotlib.pyplot as plt
from examples.seismic import Model, plot_velocity, demo_model
from devito import TimeFunction
from examples.seismic import TimeAxis
from devito import Eq, solve
from sympy import init_printing, pprint, expand, latex, simplify, factor
from examples.seismic import RickerSource
import numpy as np
import random
from examples.seismic import Receiver
import matplotlib.patches as patches
from matplotlib.ticker import MultipleLocator
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D 
import matplotlib.animation as animation
from IPython.display import HTML
from devito import Operator
from math import sin,cos
pi = 3.141592653589793238

for con in range(1000):
    start = default_timer()
    t0 = 0.
    tn = 350.
    NN = 30
    NBL = 10
    n = NN + 2*NBL
    N = (NN,NN,NN)
    model = demo_model('layers-isotropic',             # A velocity model.
                    nlayers=1,
                    shape=N,  # Number of grid points.
                    spacing=(10, 10, 10),  # Grid spacing in m.
                    nbl=NBL, space_order=2)      # boundary layer.
    vp = model.vp.data*8/3
    print(vp)
    lengthX = len(vp)
    lengthY = len(vp[0])
    lengthZ = len(vp[0][0])
    xx = lengthX
    yy = lengthX
    zz = lengthZ

    vy = random.uniform(0.4,0.8)
    vz = random.uniform(0.5,1)

    v1_z = random.uniform(0.4,1)
    v1_z_flex = random.uniform(0.6,1) * 1/10
    v1_y_flex = random.uniform(0.3,1) * 2
    v1_y_phase = random.uniform(-1,1) * 1

    v2_z = random.uniform(0.8,1)
    v2_z_flex = random.uniform(0.6,1) * 1/10
    v2_y_flex = random.uniform(0.3,1) * 2
    v2_y_phase = random.uniform(-1,1) * 1

    v3_z = random.uniform(0.8,1)
    v3_z_flex = random.uniform(0.6,1) * 1/10
    v3_y_flex = random.uniform(0.4,1) * 2
    v3_y_phase = random.uniform(-1,1) * 1

    v_ellip_x = random.uniform(0.35,1) * 3/4 * xx
    v_ellip_y = random.uniform(0.35,1) * 3/4 * yy
    v_ellip_z = random.uniform(0.35,1) * 3/4 * zz
    v_ellip_xr = random.uniform(0.3,1) * 1/4 * xx
    v_ellip_yr = random.uniform(0.3,1) * 1/4 * yy
    v_ellip_zr = random.uniform(0.3,1) * 1/8 * zz

    r = random.choice([1, -1]) * random.uniform(0.6,1) * 1/20

    timess = 1
    """ for y in range(yy):
        for z in range(zz):
                if y/(vy* yy * 3/4) + z/(vz* -2*yy) < 1 :
                    if z >= 0:
                        model.vp.data[:,y,z] = 2 *timess
                        if z > v1_z * 1/4 * zz + v1_z_flex * zz * cos((v1_y_flex*pi/yy * y) + v1_y_phase*yy):
                            model.vp.data[:,y,z] = 2.4 *timess
                            if z > v2_z * 1/2 * zz + v2_z_flex * zz * cos((v2_y_flex*pi/yy * y) + v2_y_phase*yy):
                                model.vp.data[:,y,z] = 3 *timess
                                if z > v3_z * 17/20 * zz + v3_z_flex * zz * cos((v3_y_flex*pi/yy * y) + v3_y_phase*yy):
                                    model.vp.data[:,y,z] = 4 *timess
                else :
                    if z >= 0:
                        model.vp.data[:,y,z] = 2 *timess
                        if z > r * zz + v1_z * 1/4 * zz + v1_z_flex * zz * cos((v1_y_flex*pi/yy * y) + v1_y_phase*yy):
                            model.vp.data[:,y,z] = 2.4*timess
                            if z > r * zz + v2_z * 1/2 * zz + v2_z_flex * zz * cos((v2_y_flex*pi/yy * y) + v2_y_phase*yy):
                                model.vp.data[:,y,z] = 3*timess
                                if z > r * zz + v3_z * 17/20 * zz + v3_z_flex * zz * cos((v3_y_flex*pi/yy * y) + v3_y_phase*yy):
                                    model.vp.data[:,y,z] = 4*timess """

    for x in range(round(v_ellip_x-v_ellip_xr),round(v_ellip_x+v_ellip_xr)):
        for y in range(round(v_ellip_y-v_ellip_yr),round(v_ellip_y+v_ellip_yr)):
            for z in range(round(v_ellip_z-v_ellip_zr),round(v_ellip_z+v_ellip_zr)):
                if (x - v_ellip_x)**2/(v_ellip_xr)**2 + (y - v_ellip_y)**2/(v_ellip_yr)**2 + (z - v_ellip_z)**2/(v_ellip_zr)**2 <= 1:
                    model.vp.data[x,y,z] = 1.5*timess
    vp = model.vp.data
    V = np.array(vp)
    slices = []
    for i in range(1,10):
        slices.append(int(n* i/10))
    #slices = [20,50,80, 100,130, 160, 180,210,230]

    fig, axs = plt.subplots(3, 3, figsize=(16, 16))  
    v_min = 1.5*timess
    v_max = 4*timess
    for i, ax in enumerate(axs.flatten()):
        # 选择切片
        slice_index = slices[i]
        P = V[slice_index, :, :]
        
        # 绘制切面图
        im = ax.imshow(P.T, cmap='viridis', interpolation='nearest', vmin=v_min, vmax=v_max)  # 使用viridis颜色映射，最近邻插值
        ax.set_title(f'2D Slice of 3D Array at X={slice_index}')
        ax.set_xlabel('Y axis')
        ax.set_ylabel('Z axis')
        
    cbar = fig.colorbar(im, ax=axs, orientation='vertical', fraction=0.02, pad=0.04)
    cbar.set_label('Vp(km/s)')

    # 调整子图间距
    #plt.tight_layout()
    plt.subplots_adjust(wspace=0.2, hspace=0.3)
    # 保存图像
    """ path_v_png = "/data/onlyball/v_png/"+"v_rand1_"+f"{con}"+".png"
    plt.savefig(path_v_png) """

    dt = model.critical_dt  # Time step from model grid spacing
    print(f"dt: {dt}")
    time = TimeAxis(start=t0, stop=tn, step=dt)

    u = TimeFunction(name="u", grid=model.grid, 
                    time_order=2, space_order=2,
                    save=time.num)

    pde = model.m * u.dt2 - u.laplace + model.damp * u.dt
    stencil = Eq(u.forward, solve(pde, u.forward))


    # Src is halfway across model, at depth of 0 m.
    x_extent = model.domain_size[0]
    y_extent = model.domain_size[1]

    src_coords = [model.origin[0] + x_extent/2, model.origin[1] + y_extent/2, model.origin[2]+NBL]

    f0 = 0.025  # kHz, peak frequency.
    #
    src = RickerSource(name='src', grid=model.grid, f0=f0, coordinates=src_coords, time_range=time)
    src_term = src.inject(field=u.forward, expr=src * dt**2 / model.m)


    # Recs are distributed across model, at depth of 0 m.

    x_locs = np.linspace(0, x_extent ,N[0])
    y_locs = np.linspace(0, x_extent ,N[1])
    X, Y = np.meshgrid(model.origin[0] + x_locs, model.origin[1] + y_locs)  
    
    rec_coords = [(x, y, 0) for x, y in zip(X.ravel(), Y.ravel())] 

    rec = Receiver(name='rec', npoint=N[0]*N[1], grid=model.grid, coordinates=rec_coords, time_range=time)

    rec_term = rec.interpolate(u)

    op_fwd = Operator([stencil] + src_term + rec_term)
    op_fwd(dt=model.critical_dt)
    V = V[NBL:-NBL,NBL:-NBL,NBL:-NBL]
    R = np.array(rec.data[0:100,:])
    U = np.array(u.data[0:100,NBL:-NBL,NBL:-NBL,NBL:-NBL])

    end1 = default_timer()
    print(f"第{con+1}种情况数据生成完毕,时长{end1-start}秒")

    """ path_V_data = "/data/onlyball/v_data/"+"v_data_"+f"{con}"+".npy"
    path_rec_data = "/data/onlyball/rec_data/"+"rec_data_"+f"{con}"+".npy"
    path_u_data = "/data/onlyball/u_data/"+"u_data_"+f"{con}"+".npy"
    np.save(path_V_data,V)
    #np.save(path_rec_data,R)
    np.save(path_u_data,U) """

    end2 = default_timer()
    print(f"存储数据完毕，时长{end2-end1}秒")
