"""The stylist app's endpoints: cosmetics scan and match, outfit generation, and the image proxy
the stylist app and its test page use. Moved out of the_server.py unchanged (Legal Terminal plan, change 16); each
handler imports what it needs from the_server when it runs, since the_server imports this module."""
import logging
import os
import uuid
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

import s3_storage
from llm_usage import make_openai_client

router = APIRouter()


class CosmeticScanRequest(BaseModel):
    front_s3_key: Optional[str] = None
    back_s3_key: str
    skin_type: Optional[str] = "general"
    session_id: Optional[str] = None

class CosmeticMatchRequest(BaseModel):
    product_a_s3_key: str
    product_b_s3_key: str
    skin_type: Optional[str] = "general"
    session_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Cosmetics
# ---------------------------------------------------------------------------

@router.post("/api/cosmetics/scan")
async def scan_cosmetic_product(request: CosmeticScanRequest):
    """Analyze a cosmetic product using S3 keys for its front and back label images."""
    from the_server import _context, broadcast_trace  # deferred: the_server imports this module
    if not _context.openai_api_key:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured.")

    broadcast_trace("request", f"Cosmetics scan — s3_key: {request.back_s3_key[:60]}", request.session_id,
        summary="Starting ingredient analysis for the submitted cosmetic product.")
    from resources.functions.user_functions import scan_cosmetic
    broadcast_trace("action", "Running cosmetic ingredient scan...", request.session_id,
        summary="The AI is analysing the product's ingredient list.")
    analysis = scan_cosmetic(
        front_s3_key=request.front_s3_key or "",
        back_s3_key=request.back_s3_key,
        skin_type=request.skin_type or "general",
    )

    if not analysis.get("success"):
        raise HTTPException(status_code=500, detail=analysis.get("error", "Scan failed."))

    if request.session_id and request.session_id in _context.sessions:
        state = _context.sessions[request.session_id]
        product_name = analysis.get("product_name", "this product")
        seed_message = (
            f"I've scanned **{product_name}** for you. Here's the ingredient analysis:\n\n"
            f"{analysis.get('summary', '')}\n\n"
            "Feel free to ask me anything about the ingredients or whether this product is right for you."
        )
        state.generated.append({"role": "assistant", "content": seed_message})

    broadcast_trace("cognition", "Scan complete.", request.session_id,
        summary="Ingredient scan complete. Results are ready.")
    logging.info(f"[Cosmetics Scan] {analysis.get('product_name', 'unknown')} — front: {request.front_s3_key}")
    return analysis


@router.post("/api/cosmetics/match")
async def match_cosmetic_products(request: CosmeticMatchRequest):
    """Scan two cosmetic back-label images from S3 and check if their ingredients are compatible."""
    from the_server import _context, broadcast_trace  # deferred: the_server imports this module
    if not _context.openai_api_key:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured.")

    broadcast_trace("request", f"Cosmetics match — A: {request.product_a_s3_key[:40]} B: {request.product_b_s3_key[:40]}", request.session_id,
        summary="Checking compatibility between two cosmetic products.")
    from resources.functions.user_functions import scan_cosmetic, match_cosmetics

    skin_type = request.skin_type or "general"

    broadcast_trace("action", "Scanning both products...", request.session_id,
        summary="The AI is scanning both products before checking compatibility.")
    scan_a = scan_cosmetic(front_s3_key="", back_s3_key=request.product_a_s3_key, skin_type=skin_type)
    if not scan_a.get("success"):
        raise HTTPException(status_code=500, detail=f"Failed to scan product A: {scan_a.get('error')}")

    scan_b = scan_cosmetic(front_s3_key="", back_s3_key=request.product_b_s3_key, skin_type=skin_type)
    if not scan_b.get("success"):
        raise HTTPException(status_code=500, detail=f"Failed to scan product B: {scan_b.get('error')}")

    broadcast_trace("action", "Running compatibility match...", request.session_id,
        summary="The AI is comparing the ingredient profiles of both products.")
    result = match_cosmetics(
        product_a_name=scan_a.get("product_name") or request.product_a_s3_key,
        product_a_ingredients=scan_a.get("ingredients", []),
        product_b_name=scan_b.get("product_name") or request.product_b_s3_key,
        product_b_ingredients=scan_b.get("ingredients", []),
        skin_type=skin_type,
    )

    if not result.get("success"):
        raise HTTPException(status_code=500, detail=result.get("error", "Match failed."))

    result["product_a"] = {"name": scan_a.get("product_name"), "s3_key": request.product_a_s3_key}
    result["product_b"] = {"name": scan_b.get("product_name"), "s3_key": request.product_b_s3_key}

    if request.session_id and request.session_id in _context.sessions:
        state = _context.sessions[request.session_id]
        name_a = scan_a.get("product_name", "Product A")
        name_b = scan_b.get("product_name", "Product B")
        verdict = result.get("verdict", "unknown")
        seed_message = (
            f"I've checked the compatibility of **{name_a}** and **{name_b}**. "
            f"Verdict: **{verdict}**.\n\n{result.get('summary', '')}\n\n"
            "Feel free to ask me anything about using these products together."
        )
        state.generated.append({"role": "assistant", "content": seed_message})

    broadcast_trace("cognition", "Match complete.", request.session_id,
        summary="Compatibility check complete. Results are ready.")
    logging.info(f"[Cosmetics Match] {scan_a.get('product_name')} + {scan_b.get('product_name')} → {result.get('verdict')}")
    return result


@router.post("/api/tailor/generate")
async def tailor_generate_outfit(
    image: UploadFile = File(..., description="PNG canvas snapshot of the T-pose outfit"),
    gender: str = Form(..., description="MALE or FEMALE"),
):
    """
    REST endpoint for the Generate Outfit feature.
    Accepts a canvas blob (PNG) from OutfitPreviewCanvas.getBlob() plus the
    user's gender, calls gpt-image-1, uploads the result to S3, and returns
    a presigned GET URL. Separate from the WebSocket [tailor] persona which
    takes individual garment URLs.
    """
    from the_server import _context, broadcast_trace  # deferred: the_server imports this module
    if not _context.openai_api_key:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured.")

    gender_upper = (gender or "MALE").strip().upper()
    if gender_upper not in ("MALE", "FEMALE"):
        raise HTTPException(status_code=422, detail="gender must be MALE or FEMALE")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="image file is empty")

    broadcast_trace("request", f"Tailor outfit generation — gender: {gender_upper}", None,
        summary=f"Generating a {gender_upper.lower()} outfit render from the uploaded canvas snapshot.")

    import base64
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    gender_word = "female" if gender_upper == "FEMALE" else "male"

    prompt = (
        f"Using the provided garment images as the only reference, create a premium ghost mannequin "
        f"fashion product photograph combining all garments into one complete outfit. "
        f"Reproduce EVERY garment EXACTLY as shown — same color, same cut, same length, same fabric texture, "
        f"same prints, logos, patterns, stitching, proportions, wrinkles, folds, and construction details. "
        f"Do not substitute, redesign, replace, simplify, or generate alternative versions of any garment. "
        f"Reconstruct the outfit on a completely invisible {gender_word} mannequin with realistic body volume, "
        f"natural garment draping, and accurate layering. The mannequin must be entirely hidden — "
        f"no visible head, neck, face, arms, hands, wrists, legs, feet, ankles, skin, mannequin parts, or display stands. "
        f"Subtle luxury pose: one leg slightly forward, weight shifted to back leg, slight knee bend, "
        f"relaxed shoulders, clean editorial silhouette. "
        f"If shoes are present, they must appear naturally worn with no visible feet, ankles, or shoe interiors. "
        f"If a trouser or skirt hem falls above the shoe collar, the gap between hem and shoe must be empty white space — never skin, ankle, or leg. "
        f"If the hem reaches the shoe, it must meet the shoe collar with zero gap — no skin visible between hem and shoe. "
        f"If a bag is present, it must hang from the shoulder strap alone — no visible hand, wrist, or fingers gripping the strap or the bag body. "
        f"All accessories (belts, scarves, jewelry) must appear worn on the invisible mannequin with no body parts visible. "
        f"If any top is a crop top, tube top, or tank top, any exposed midriff, torso, or armhole area must show empty space or the garment's interior edge — never skin, flesh, or body. "
        f"Shoulder straps and armholes must not reveal shoulder skin, arm skin, or collarbone — the mannequin is entirely invisible beneath. "
        f"Any gap between garments (e.g., between a crop top hem and a waistband) must be empty space, not skin. "
        f"Studio-quality luxury e-commerce fashion photography. Centered full-body view. "
        f"Pure white seamless background (#FFFFFF). Ultra-sharp focus. Professional catalog lighting. "
        f"Negative: visible body parts, mannequin structure, display stand, floor reflection, "
        f"extra garments, duplicated clothing, watermark, cropped outfit, redesigned clothing, "
        f"visible hands, visible wrists, visible fingers, visible ankles, visible socks, skin at hem, skin at cuff, "
        f"shoe interior visible, trouser hem floating above shoe, leg between hem and shoe, ankle between hem and shoe, garment color changed, garment style changed, "
        f"hand gripping bag, hand on strap, wrist near bag, "
        f"visible midriff skin, visible torso skin, visible shoulder skin, visible collarbone, visible armhole skin, "
        f"skin between garments, flesh gap, exposed body between top and bottom."
    )

    from openai import OpenAI
    client = make_openai_client(api_key=_context.openai_api_key)
    try:
        broadcast_trace("action", "Calling gpt-image-1 to render the combined outfit...", None,
            summary="The AI is generating a ghost-mannequin product photo from the garment canvas.")
        gen = client.images.edit(
            model="gpt-image-1",
            image=("outfit.png", image_bytes, "image/png"),
            prompt=prompt,
            n=1,
        )

        image_b64 = gen.data[0].b64_json if gen.data else None

        if not image_b64:
            raise HTTPException(status_code=500, detail="No image returned by gpt-image-1.")

        result_bytes = base64.b64decode(image_b64)

        tailor_bucket = os.getenv("TAILOR_S3_BUCKET_NAME")
        tailor_region = os.getenv("TAILOR_AWS_REGION")
        s3_key = f"tailor/generated/{uuid.uuid4()}.png"

        uploaded = s3_storage.upload_bytes_to_s3(
            result_bytes, s3_key, content_type="image/png",
            bucket_name=tailor_bucket, region=tailor_region,
        )
        if not uploaded:
            raise HTTPException(status_code=500, detail="Failed to upload generated outfit image to S3.")

        image_url = s3_storage.generate_presigned_get(
            s3_key, bucket_name=tailor_bucket, region=tailor_region,
        )
        if not image_url:
            raise HTTPException(status_code=500, detail="Failed to generate presigned URL.")

        logging.info(f"[tailor_generate_outfit] gender={gender_upper} s3_key={s3_key}")
        broadcast_trace("cognition", f"Outfit render complete — s3_key: {s3_key}", None,
            summary="Outfit render complete and uploaded.")
        return {"success": True, "image_url": image_url, "s3_key": s3_key, "gender": gender_upper}

    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"[tailor_generate_outfit] Failed: {e}")
        broadcast_trace("cognition", f"Outfit render failed — {e}", None,
            summary="Outfit render failed due to an error.")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/proxy-image")
async def proxy_image(url: str = Query(..., description="Public image URL to proxy")):
    """Fetches a public image server-side and returns it, so canvas.toBlob() works without CORS
    taint (testers/test_tailor.html and the stylist app). image_proxy.fetch_image refuses private,
    internal and cloud-metadata addresses (after DNS and on every redirect), anything that isn't an
    image, and images over its size cap."""
    import asyncio
    import image_proxy
    try:
        data, content_type = await asyncio.to_thread(image_proxy.fetch_image, url)
    except image_proxy.ImageProxyError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    return Response(content=data, media_type=content_type, headers={
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
        "Cache-Control": "private, max-age=300",
    })
