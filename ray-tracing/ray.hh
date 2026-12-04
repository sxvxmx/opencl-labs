#ifndef RAY_HH
#define RAY_HH

#include "vector.hh"

template <class T, int N> class Ray {
    Vector<T, N> _origin, _direction;

  public:
    Ray() = default;
    Ray(const Vector<T, N> &origin, const Vector<T, N> &direction)
        : _origin(origin), _direction(direction) {}
    const Vector<T, N> &origin() const { return _origin; }
    const Vector<T, N> &direction() const { return _direction; }
    Vector<T, N> point_at(T t) const { return origin() + t * direction(); }
};

#endif // vim:filetype=cpp
