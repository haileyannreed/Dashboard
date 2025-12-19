# GDP Nowcasting Dashboard

Interactive dashboard for visualizing GDP nowcasting using Artificial Neural Networks and the FRED-MD dataset.

## Deployment Instructions for Render

### Step 1: Create a GitHub Repository

1. Go to [GitHub](https://github.com) and create a new repository
2. Name it something like `gdp-nowcasting-dashboard`
3. Keep it public (required for Render free tier)
4. Don't initialize with README (we already have files)

### Step 2: Push Your Code to GitHub

Run these commands in your terminal from this directory:

```bash
git init
git add .
git commit -m "Initial commit: GDP Nowcasting Dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/gdp-nowcasting-dashboard.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

### Step 3: Deploy to Render

1. Go to [Render](https://render.com) and sign up/login (use your GitHub account)
2. Click "New +" and select "Web Service"
3. Connect your GitHub repository
4. Render will auto-detect the `render.yaml` configuration
5. Click "Create Web Service"
6. Wait 5-10 minutes for the first build

### Step 4: Get Your Live URL

Once deployed, you'll get a URL like:
```
https://gdp-nowcasting-dashboard.onrender.com
```

Add this link to your portfolio!

## Required Files (Already Included)

- `app.py` - Main Dash application
- `requirements.txt` - Python dependencies
- `render.yaml` - Render deployment configuration
- `.gitignore` - Files to ignore in git
- All CSV and HTML data files

## Local Development

To run locally:

```bash
pip install -r requirements.txt
python app.py
```

Then visit `http://localhost:8050`

## Notes

- Free tier on Render may spin down after inactivity (takes 30-60 seconds to wake up)
- The app will be fully interactive and functional
- All visualizations will work exactly as they do locally
