import exifread

# -------------------------------------------------
# EXIF / METADATA EXTRACTION
# -------------------------------------------------
def extract_metadata(path):
    """
    Extract EXIF metadata and detect GPS / AI watermarks

    Returns:
        meta (dict)
        gps_exif (bool)
        synthid (bool)
    """

    meta = {}
    gps_exif = False
    synthid = False

    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False)

            for key, value in tags.items():
                meta[key] = str(value)

                if "GPS" in key:
                    gps_exif = True

                if "C2PA" in key or "SynthID" in key:
                    synthid = True

    except Exception as e:
        return {}, False, False

    return meta, gps_exif, synthid
