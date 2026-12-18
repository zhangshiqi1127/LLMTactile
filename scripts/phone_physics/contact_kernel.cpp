// Sampled fingertips against a rotating ellipsoid or the legacy sphere.
// SI units except indentation in mm and compliance in mm / N^(2/3).
#include <algorithm>
#include <cmath>

struct Vec {
  double x, y, z;
  Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
  Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
  Vec operator*(double s) const { return {x * s, y * s, z * s}; }
  double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
  double sq() const { return dot(*this); }
  double norm() const { return std::sqrt(sq()); }
  Vec cross(Vec b) const {
    return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
  }
};
struct Quat {
  double w;
  Vec v;
  Vec apply(Vec a) const { return a + v.cross(a * w + v.cross(a)) * 2; }
  Vec inverse(Vec a) const { return a + v.cross(v.cross(a) - a * w) * 2; }
  void advance(Vec omega, double dt) {
    Vec d = omega * (.5 * dt);
    Vec next = v + d * w + d.cross(v);
    w -= d.dot(v);
    double scale = 1 / std::sqrt(w * w + next.sq());
    v = next * scale;
    w *= scale;
  }
};
struct Shape {
  Vec axes;
  Quat initial;
  double height, skin, give, drop;
};
static_assert(sizeof(Shape) == 11 * sizeof(double));
struct Frame {
  Vec x, y, z;
  Vec map(Vec a) const { return x * a.x + y * a.y + z * a.z; }
};
// Axis vectors scaled to give Q=R diag(a^2) R^T, or its inverse.
static Frame metric(const Quat &q, Vec a) {
  auto col = [&](Vec e) {
    Vec u = q.inverse(e);
    return q.apply({a.x * u.x, a.y * u.y, a.z * u.z});
  };
  return {col({1, 0, 0}), col({0, 1, 0}), col({0, 0, 1})};
}
struct Extra {
  double recession, slip;
};
struct Patch {
  Vec shear, twist;
  // Elastic pre-slip displacement. Project both traction and memory onto the
  // Coulomb disk so stored energy does not grow indefinitely during sliding.
  Vec tangent(Vec vel, Vec n, double dt, double k, double limit, double drop,
              double &slip) {
    vel = vel - n * vel.dot(n);
    shear = shear + vel * dt - n * shear.dot(n);
    Vec f = (shear + vel * .002) * k;
    // Speed weakening only during relative tangential motion. Slip is the
    // accumulated sliding distance while the friction cone is active.
    limit *= 1 - drop * vel.sq() / (vel.sq() + .012 * .012);
    if (f.sq() > limit * limit) {
      slip += dt * vel.norm();
      f = f * (limit / f.norm());
      shear = f * (1 / k);
    }
    return f;
  }
  Vec drag(Vec w, double dt, double load, double arm) {
    if (arm <= 0)
      return {};
    twist = twist - w * dt;
    double kt = arm * arm * 2000, cap = load * arm;
    Vec m = (twist - w * .004) * kt;
    if (m.sq() > cap * cap) {
      m = m * (cap / m.norm());
      twist = m * (1 / kt);
    }
    return m;
  }
};
struct State {
  Vec pos, v, w;
};
struct Wrench {
  Vec force, moment;
  double normal[2];
};
struct Config {
  double mass, r, mu, compliance, patch, step, x, y;
};
static_assert(sizeof(State) == 9 * sizeof(double) &&
              sizeof(Wrench) == 8 * sizeof(double) &&
              sizeof(Patch) == 6 * sizeof(double) &&
              sizeof(Config) == 8 * sizeof(double));

static Wrench contact(const State &s, const Config &c, Patch *memory, int n,
                      const Vec *a, const Vec *b, double alpha, double period,
                      double dt, double effort, const Shape &shape,
                      Quat rotation, Extra *extra) {
  const bool oriented = shape.axes.x > 0;
  Frame G{};
  Vec floor_offset{0, 0, -c.r};
  if (oriented) {
    Vec a = shape.axes;
    Vec sq{a.x * a.x, a.y * a.y, a.z * a.z};
    G = metric(rotation, {1 / sq.x, 1 / sq.y, 1 / sq.z});
    // Calibrate the ellipsoid's support to the actual mesh at t=0.
    Vec r = metric(rotation, sq).z;
    double scale = shape.height / std::sqrt(metric(shape.initial, sq).z.z);
    floor_offset = r * (-scale / std::sqrt(r.z));
  }
  Wrench result{};
  for (int j = 0; j < 3; j++) {
    Vec normal{0, 0, 1}, vel{};
    Vec offset = floor_offset;
    double penetration = (.2 - floor_offset.z - s.pos.z) * 1000;
    double last = extra[j].recession;
    extra[j].recession *= std::exp(-dt / .018);
    if (oriented && j < 2) {
      // First-order signed distance to the rotating contact envelope.
      double max_depth = 0, weight = 0;
      offset = {};
      normal = {};
      double skin = shape.skin - .001 * last;
      for (int k = j * n; k < (j + 1) * n; k++) {
        Vec ds = b[k] - a[k], r = a[k] + ds * alpha - s.pos;
        Vec gradient = G.map(r);
        double rho2 = r.dot(gradient);
        if (rho2 > 1.55 || rho2 < 1e-12)
          continue;
        double mag = gradient.norm(), rho = std::sqrt(rho2);
        double depth = (1 - rho) * rho / mag + skin;
        if (depth <= 0)
          continue;
        max_depth = std::max(depth, max_depth);
        weight += depth;
        normal = normal - gradient * (depth / mag);
        vel = vel + ds * depth;
        offset = offset + r * depth;
      }
      if (weight <= 0 || normal.sq() < 1e-36) {
        memory[j] = {};
        continue;
      }
      normal = normal * (1 / normal.norm());
      vel = vel * (1 / (period * weight));
      offset = offset * (1 / weight);
      penetration = max_depth * 1000;
    } else if (j < 2) {
      // The closest taxel controls the indentation, the pressure-weighted
      // patch controls the contact direction and the moving material point.
      double closest = c.r * c.r, weight = 0;
      normal = {};
      for (int k = j * n; k < (j + 1) * n; k++) {
        Vec ds = b[k] - a[k], d = s.pos - (a[k] + ds * alpha);
        double dist = d.sq(), p = c.r * c.r - dist;
        if (p <= 0)
          continue;
        closest = std::min(dist, closest);
        weight += p;
        normal = normal + d * p;
        vel = vel + ds * p;
      }
      if (weight == 0 || normal.sq() < 1e-36) {
        memory[j] = {};
        continue;
      }
      normal = normal * (1 / normal.norm());
      vel = vel * (1 / (weight * period));
      penetration = (c.r - std::sqrt(closest)) * 1000;
    }
    if (penetration <= 0) {
      memory[j] = {};
      continue;
    }
    if (!oriented)
      offset = normal * (-c.r + penetration * .0005);
    Vec rel = vel - s.v - s.w.cross(offset);
    double coeff = j == 2 ? .14 : c.compliance;
    double stiffness = 1500 * std::sqrt(penetration / coeff) / coeff;
    double load =
        std::max(0., std::pow(penetration / coeff, 1.5) +
                         .6 * std::sqrt(stiffness * c.mass) * rel.dot(normal));
    // A finite drive supplies diminishing force at high indentation.
    // -1 preserves the prescribed-motion Hertz baseline. A positive budget
    // alone never creates contact. Use the same force for friction and torque.
    if (j < 2 && effort >= 0) {
      const double ratio = load / std::max(1e-12, effort);
      load =
          effort == 0
              ? 0
              : load / std::sqrt(std::sqrt(1 + ratio * ratio * ratio * ratio));
    }
    if (j < 2) {
      result.normal[j] = load;
      // Simulated load drives the elastic retreat on the next substep.
      extra[j].recession +=
          std::clamp(shape.give * (load - .85 * std::max(0., effort)), -2.,
                     3.) *
          (1 - std::exp(-dt / .018));
    }
    if (load <= 0) {
      memory[j] = {};
      continue;
    }
    Vec tang = memory[j].tangent(
        rel, normal, dt, std::min(stiffness, 4000.) * .65,
        load * (j == 2 ? .55 : c.mu), j == 2 ? 0 : shape.drop, extra[j].slip);
    Vec m = memory[j].drag(s.w, dt, load, j == 2 ? .002 : c.patch);
    result.force = result.force + normal * load + tang;
    result.moment = result.moment +
                    offset.cross(oriented ? normal * load + tang : tang) + m;
  }
  return result;
}

// External wrenches for Genesis. Gravity and free body integration belong to
// the engine.
extern "C" void batched(int count, int n, double dt, const Config *cfg,
                        const State *state, Patch *mem, const Vec *a,
                        const Vec *b, const double *effort, Wrench *out,
                        const Shape *shape, const Quat *rot, Extra *extra) {
  for (int i = 0; i < count; i++)
    out[i] =
        contact(state[i], cfg[i], mem + 3 * i, n, a + 2 * n * i, b + 2 * n * i,
                0., dt, dt, effort[i], shape[i], rot[i], extra + 3 * i);
}

// Fast profile search. Same wrench, isotropic inertia instead of full mesh
// inertia.
extern "C" int rollout(int frames, int n, const double *t, const Vec *cloud,
                       const Config *config, const double *effort, double *res,
                       const Shape *shape) {
  const Config &c = *config;
  bool oriented = shape->axes.x > 0;
  Quat rot = shape->initial;
  State s{{c.x, c.y, .2 + (oriented ? shape->height : c.r)}, {}, {}};
  Extra extra[3]{};
  Vec a = shape->axes;
  Vec I =
      Vec{a.y * a.y + a.z * a.z, a.x * a.x + a.z * a.z, a.x * a.x + a.y * a.y} *
      (.2 * c.mass);
  Patch pads[3]{};
  const double inertia = .4 * c.mass * c.r * c.r;
  Wrench w{};
  for (int i = 0; i < frames; i++) {
    double *p = res + i * (oriented ? 9 : 5);
    if (oriented) {
      p[5] = extra[0].slip * 1000;
      p[6] = extra[1].slip * 1000;
      p[7] = extra[0].recession;
      p[8] = extra[1].recession;
    }
    p[0] = s.pos.x;
    p[1] = s.pos.y;
    p[2] = s.pos.z;
    p[3] = w.normal[0];
    p[4] = w.normal[1];
    if (i == frames - 1)
      break;
    double T = t[i + 1] - t[i];
    int count = std::ceil(T / c.step);
    double dt = T / count;
    for (int sub = 0; sub < count; sub++) {
      w = contact(s, c, pads, n, cloud + 2 * i * n, cloud + 2 * (i + 1) * n,
                  double(sub) / count, T, dt,
                  effort[i] + (effort[i + 1] - effort[i]) * sub / count, *shape,
                  rot, extra);
      s.v = s.v + w.force * (dt / c.mass);
      s.v.z -= dt * 9.81;
      if (oriented) {
        Vec omega = rot.inverse(s.w);
        Vec tau = rot.inverse(w.moment) -
                  omega.cross({I.x * omega.x, I.y * omega.y, I.z * omega.z});
        s.w = s.w + rot.apply({tau.x / I.x, tau.y / I.y, tau.z / I.z}) * dt;
        rot.advance(s.w, dt);
      } else
        s.w = s.w + w.moment * (dt / inertia);
      s.pos = s.pos + s.v * dt;
      if (!std::isfinite(s.pos.sq()) || s.v.sq() > 64 || s.w.sq() > 1e6)
        return -1;
    }
  }
  return 0;
}
