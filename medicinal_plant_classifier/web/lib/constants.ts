// Real class names from dataset/train (alphabetical, matches Keras ordering).
export const CLASS_NAMES = [
  'Arive-Dantu',
  'Basale',
  'Betel',
  'Crape_Jasmine',
  'Curry',
  'Drumstick',
  'Fenugreek',
  'Guava',
  'Hibiscus',
  'Indian_Beech',
  'Indian_Mustard',
  'Jackfruit',
  'Jamun',
  'Jasmine',
  'Karanda',
  'Lemon',
  'Mango',
  'Mexican_Mint',
  'Mint',
  'Neem',
  'Oleander',
  'Parijata',
  'Peepal',
  'Pomegranate',
  'Rasna',
  'Rose_apple',
  'Roxburgh_fig',
  'Sandalwood',
  'Tulsi',
];

export interface PlantInfo {
  scientific: string;
  family?: string;
  uses?: string;
}

// A small curated lookup. Keys exactly match the dataset folder names.
export const PLANT_INFO: Record<string, PlantInfo> = {
  Tulsi: { scientific: 'Ocimum tenuiflorum', family: 'Lamiaceae', uses: 'Adaptogen, respiratory tonic' },
  Neem: { scientific: 'Azadirachta indica', family: 'Meliaceae', uses: 'Antibacterial, dermatological' },
  Hibiscus: { scientific: 'Hibiscus rosa-sinensis', family: 'Malvaceae', uses: 'Cardiotonic, hair tonic' },
  Mint: { scientific: 'Mentha spicata', family: 'Lamiaceae', uses: 'Carminative, antispasmodic' },
  Mexican_Mint: { scientific: 'Plectranthus amboinicus', family: 'Lamiaceae', uses: 'Cough, indigestion' },
  Curry: { scientific: 'Murraya koenigii', family: 'Rutaceae', uses: 'Hepatoprotective, anti-diabetic' },
  Mango: { scientific: 'Mangifera indica', family: 'Anacardiaceae', uses: 'Astringent, antitussive' },
  Guava: { scientific: 'Psidium guajava', family: 'Myrtaceae', uses: 'Antidiarrheal, hypoglycaemic' },
  Drumstick: { scientific: 'Moringa oleifera', family: 'Moringaceae', uses: 'Nutritive, anti-inflammatory' },
  Jamun: { scientific: 'Syzygium cumini', family: 'Myrtaceae', uses: 'Hypoglycaemic, astringent' },
  Lemon: { scientific: 'Citrus limon', family: 'Rutaceae', uses: 'Vitamin C, antibacterial' },
  Pomegranate: { scientific: 'Punica granatum', family: 'Lythraceae', uses: 'Antioxidant, antimicrobial' },
  Jasmine: { scientific: 'Jasminum officinale', family: 'Oleaceae', uses: 'Sedative, dermatological' },
  Crape_Jasmine: { scientific: 'Tabernaemontana divaricata', family: 'Apocynaceae', uses: 'Analgesic, ophthalmic' },
  Sandalwood: { scientific: 'Santalum album', family: 'Santalaceae', uses: 'Antiseptic, cooling' },
  Peepal: { scientific: 'Ficus religiosa', family: 'Moraceae', uses: 'Cardiotonic, anti-asthmatic' },
  Jackfruit: { scientific: 'Artocarpus heterophyllus', family: 'Moraceae', uses: 'Antibacterial, demulcent' },
  Parijata: { scientific: 'Nyctanthes arbor-tristis', family: 'Oleaceae', uses: 'Anti-inflammatory, antipyretic' },
  Oleander: { scientific: 'Nerium oleander', family: 'Apocynaceae', uses: 'Cardioactive (caution: toxic)' },
  Karanda: { scientific: 'Carissa carandas', family: 'Apocynaceae', uses: 'Astringent, antiscorbutic' },
  Rasna: { scientific: 'Pluchea lanceolata', family: 'Asteraceae', uses: 'Anti-arthritic, neuralgic' },
  Indian_Beech: { scientific: 'Pongamia pinnata', family: 'Fabaceae', uses: 'Dermatological, antiseptic' },
  Indian_Mustard: { scientific: 'Brassica juncea', family: 'Brassicaceae', uses: 'Stimulant, rubefacient' },
  Fenugreek: { scientific: 'Trigonella foenum-graecum', family: 'Fabaceae', uses: 'Galactagogue, hypoglycaemic' },
  Betel: { scientific: 'Piper betle', family: 'Piperaceae', uses: 'Stimulant, antiseptic' },
  Roxburgh_fig: { scientific: 'Ficus auriculata', family: 'Moraceae', uses: 'Diuretic, demulcent' },
  Rose_apple: { scientific: 'Syzygium jambos', family: 'Myrtaceae', uses: 'Astringent, antiseptic' },
  'Arive-Dantu': { scientific: 'Amaranthus viridis', family: 'Amaranthaceae', uses: 'Nutritive, diuretic' },
  Basale: { scientific: 'Basella alba', family: 'Basellaceae', uses: 'Demulcent, mild laxative' },
};

export interface ModelSpec {
  key: string;
  displayName: string;
  project: 'project1' | 'project2';
  inputSize: 128 | 224;
  backbone: string;
  accuracy: number;
  ensembleWeight: number;
  notes: string;
}

// From models/registry.py + the README evaluation table.
export const MODELS: ModelSpec[] = [
  {
    key: 'project2_mobilenetv2',
    displayName: 'MobileNetV2 (TL)',
    project: 'project2',
    inputSize: 224,
    backbone: 'MobileNetV2',
    accuracy: 0.9751,
    ensembleWeight: 1.4,
    notes: 'Strongest single member. Two-phase transfer learning at 224 px.',
  },
  {
    key: 'project2_efficientnetb0',
    displayName: 'EfficientNetB0 (TL)',
    project: 'project2',
    inputSize: 224,
    backbone: 'EfficientNetB0',
    accuracy: 0.9644,
    ensembleWeight: 1.3,
    notes: 'Strong second; complements MobileNet on hard classes.',
  },
  {
    key: 'project2_custom_cnn',
    displayName: 'Custom CNN (224)',
    project: 'project2',
    inputSize: 224,
    backbone: 'MobileNetV2 + custom dense head',
    accuracy: 0.9537,
    ensembleWeight: 1.0,
    notes: 'Custom dense head over the MobileNet backbone.',
  },
  {
    key: 'project1_leaf_cnn',
    displayName: 'Leaf CNN (128)',
    project: 'project1',
    inputSize: 128,
    backbone: 'MobileNetV2 + P1 head',
    accuracy: 0.9004,
    ensembleWeight: 0.9,
    notes: 'Smaller-input member; adds size-diversity to the ensemble.',
  },
  {
    key: 'project1_vgg_scratch',
    displayName: 'VGG Scratch (128)',
    project: 'project1',
    inputSize: 128,
    backbone: 'VGG-style head, SGD momentum',
    accuracy: 0.8932,
    ensembleWeight: 0.8,
    notes: 'Trained from scratch; brings architectural diversity.',
  },
  {
    key: 'project2_mobilenet_l2',
    displayName: 'MobileNet L2 (128)',
    project: 'project2',
    inputSize: 128,
    backbone: 'MobileNetV2 + L2-regularized head',
    accuracy: 0.8648,
    ensembleWeight: 0.7,
    notes: 'L2-regularized head; extra ensemble diversity.',
  },
];

export const ENSEMBLE_ACCURACY = 0.9822;
export const NUM_CLASSES = CLASS_NAMES.length;

export const CONTRIBUTORS = [
  { name: 'Prathmesh Pandey', role: 'Researcher & Developer' },
];

export function prettyClassName(name: string) {
  return name.replace(/_/g, ' ').replace(/-/g, ' ');
}
