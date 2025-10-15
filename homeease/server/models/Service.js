import mongoose from 'mongoose';

const serviceSchema = new mongoose.Schema(
  {
    name: { type: String, required: true, trim: true },
    category: {
      type: String,
      required: true,
      enum: ['Cleaning', 'Plumbing', 'Painting', 'Decorating', 'Gardening', 'Electrical', 'Tool Rental'],
    },
    description: { type: String, required: true },
    basePrice: { type: Number, required: true, min: 0 },
    image: { type: String },
    availableWorkers: [{ type: mongoose.Schema.Types.ObjectId, ref: 'User' }],
    rating: { type: Number, default: 0 },
    reviewsCount: { type: Number, default: 0 },
    location: { city: String, state: String },
  },
  { timestamps: true }
);

export const Service = mongoose.model('Service', serviceSchema);
