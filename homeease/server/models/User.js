import mongoose from 'mongoose';
import bcrypt from 'bcryptjs';

const userSchema = new mongoose.Schema(
  {
    name: { type: String, required: true, trim: true },
    email: { type: String, required: true, unique: true, lowercase: true, index: true },
    password: { type: String, required: true, minlength: 6 },
    role: { type: String, enum: ['customer', 'worker', 'admin'], default: 'customer' },
    contactInfo: {
      phone: { type: String },
      altPhone: { type: String },
    },
    address: {
      street: String,
      city: String,
      state: String,
      zip: String,
      country: String,
      geo: {
        lat: Number,
        lng: Number,
      },
    },
    profileImage: { type: String },
    rating: { type: Number, default: 0 },
    reviewsCount: { type: Number, default: 0 },
    specialties: [{ type: String }],
    experienceYears: { type: Number, default: 0 },
    availability: [{ date: String, slots: [String] }],
  },
  { timestamps: true }
);

userSchema.pre('save', async function (next) {
  if (!this.isModified('password')) return next();
  const salt = await bcrypt.genSalt(10);
  this.password = await bcrypt.hash(this.password, salt);
  next();
});

userSchema.methods.comparePassword = async function (candidate) {
  return bcrypt.compare(candidate, this.password);
};

export const User = mongoose.model('User', userSchema);
