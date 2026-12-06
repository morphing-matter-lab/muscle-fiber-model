import numpy as np
import pyvista as pv
import polyscope as ps
import fabsim_py
import igl

fixed_dofs = []

def fix_dofs_in_circle(radius, center, V, shift=0):
  for i in range(V.shape[0]):
    if np.linalg.norm(center - V[i, :2]) < radius + 1e-6:
      if (center @ center) - (V[i, :2] @ center) < shift * np.sqrt(center @ center):
        fixed_dofs.append(i)


def extract_parameters(Phi):
  phi_p = np.empty(F.shape[0])
  eta = np.empty(F.shape[0])
  dirs = np.empty((F.shape[0], 2))

  for j in range(F.shape[0]):
    phi_p[j] = Phi[2 * j, 0] + Phi[2 * j + 1, 1]
    M = Phi[2 * j : 2 * (j + 1), :] / phi_p[j]
    w, v = np.linalg.eig(M)
    if w[0] > 0.5:
      dirs[j,:] = v[0]
      eta[j] = w[1]
    else:
      dirs[j,:] = v[1]
      eta[j] = w[0]
  dirs[:,1] *= -1 
  return phi_p, eta, dirs



ps.init()
ps.load_color_map("twilight", "data/twilight_colormap.png");
ps.set_give_focus_on_show(True)
ps.set_ground_plane_mode("shadow_only")

ps.set_navigation_style("planar")
ps.set_view_projection_mode("orthographic")
ps.set_SSAA_factor(3)


mesh = pv.read("data/top_surface_ultrahighres_deflect.obj")
P = np.array(mesh.points, dtype=np.float64)
F = np.array(mesh.faces, dtype=np.int32)
F = F.reshape((F.shape[0] // 4, 4))[:, 1:]
P = P[:,:2]

fixed_dofs = []

fix_dofs_in_circle(0.75, np.array([2.2, 0]), P, 0.4)
fix_dofs_in_circle(0.75, np.array([-2.2, 0]), P, 0.4)

fixed_dofs = np.sort(fixed_dofs)

ps.set_view_from_json('{"farClipRatio":20.0,"fov":16.0,"nearClipRatio":0.005,"projectionMode":"Orthographic","viewMat":[1.0,0.0,0.0,0.0,0.0,0.997785151004791,0.0665190145373344,0.000246047973632812,0.0,0.0665190145373344,0.997785151004791,-25.5602951049805,0.0,0.0,0.0,1.0],"windowHeight":1964,"windowWidth":3456}')

ps_mesh = ps.register_surface_mesh("Initial mesh", P, F, smooth_shade=True, enabled=True, color=(42/255, 53/255, 213/255), edge_width=1, material="flat")
ps.set_view_from_json('{"fov":20.0')
ps.show()

# simulation parameters
sigma = 74.2
k0 = 8e-3
k1 = 8e-3
kd = 1e-4
k_post = 7
V = P.copy()
Phi = np.zeros((2 * F.shape[0], 2))
vel = np.zeros(P.shape[0] * 2)

ps.remove_all_structures()

ps_mesh = ps.register_surface_mesh("Simulation mesh", P, F, smooth_shade=True, enabled=True, color=(42/255, 53/255, 213/255), edge_width=0, material="flat")

fixed_dofs = []

fix_dofs_in_circle(0.75, np.array([2.2, 0]), P, 0.8)
fix_dofs_in_circle(0.75, np.array([-2.2, 0]), P, 0.8)

fixed_dofs = np.sort(fixed_dofs)

sim_time = 72
n_steps = int(10 * sim_time)
for i in range(n_steps):
  if i < 60:
    n_substeps = 45
  elif i < 120:
    n_substeps = 90
  elif i < 190:
    n_substeps = 180
  elif i < 320:
    n_substeps = 360
  else:
    n_substeps = 720

  # change these a and b coefficients to follow a different compaction curve
  a = 1.309
  b = 0.5515
  t_0 = (1 / a)**(-1/b)
  stretch = 1 / np.sqrt(a * (t_0 + (i + np.linspace(0, 1, n_substeps, endpoint=False)) / 10)**(-b))

  V_prev = V.copy()
  Phi_prev = Phi.copy()
  fabsim_py.implicit_euler_sqrt(Phi, V, vel, P, F, fixed_dofs, stretch, 0.49, sigma, k0, 0, k1, kd, 360 / n_substeps, n_substeps)
  A = igl.doublearea(V, F)
  if(np.min(A) < 0):
    print(f"Error: inverted triangles with negative area = {np.min(A)}")
    break

  if i == 30:
    V_30 = V.copy()
    Phi_30 = Phi.copy()
    np.save('data/V_30.npy', V_30)
    np.save('data/Phi_30.npy', Phi_30)
  if i == 719:
    V_720 = V.copy()
    Phi_720 = Phi.copy()
    np.save('data/V_720.npy', V_720)
    np.save('data/Phi_720.npy', Phi_720)
  
  ps_mesh.update_vertex_positions(V)

  phi_p = np.empty(F.shape[0])
  eta = np.empty(F.shape[0])
  # dirs = np.empty((F.shape[0], 2))

  for j in range(F.shape[0]):
    phi_p[j] = Phi[2 * j, 0] + Phi[2 * j + 1, 1]
    M = Phi[2 * j : 2 * (j + 1), :] / phi_p[j]
    w, v = np.linalg.eig(M)
    if w[0] > 0.5:
      # dirs[j,:] = v[0]
      eta[j] = w[1]
    else:
      # dirs[j] = v[1]
      eta[j] = w[0]

  # dirs[:,1] *= -1 
  # dirs = dirs * (0.5 - eta[:,None])**2

  ps_mesh.add_scalar_quantity("eta", eta, defined_on='faces', vminmax = (0, 0.5), enabled=True, cmap="turbo")
  # ps_mesh.add_scalar_quantity("phi_p", phi_p, defined_on='faces', vminmax = (0, 0.05), enabled=False, cmap="turbo")
  # ps_mesh.add_vector_quantity("dirs", 0.2 * dirs, defined_on='faces', enabled=True, vectortype='ambient', radius=0.0003, material="flat", color=(0.5,0.5,0.5))

  ps.screenshot()
  # ps.show()

  if i < 41:
    fixed_dofs = []

    fix_dofs_in_circle(0.75, np.array([2.2, 0]), P, 0.8 - 0.01 * i)
    fix_dofs_in_circle(0.75, np.array([-2.2, 0]), P, 0.8 - 0.01 * i)

    fixed_dofs = np.sort(fixed_dofs)