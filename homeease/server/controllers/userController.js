import { User } from '../models/User.js';

export async function getUserById(req, res, next) {
  try {
    const user = await User.findById(req.params.id).select(
      'name role rating reviewsCount specialties experienceYears availability profileImage contactInfo city address'
    );
    if (!user) return res.status(404).json({ success: false, message: 'User not found' });
    res.json({ success: true, user });
  } catch (err) {
    next(err);
  }
}
